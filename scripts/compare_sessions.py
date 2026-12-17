#!/usr/bin/env python3
"""Compare run segments in ``sessions/<id>/events.jsonl`` (baseline vs candidate).

Only fields present in both old and new logs are used. Old ``tool.called``
events mostly carry ``args: null`` (only ``args_keys``), so argument-based
metrics are restricted to ``args_keys``.

A run segment starts at a ``session.started`` event and ends at the next
``mission.complete`` (or the next ``session.started`` / end of file).

Usage:
    python scripts/compare_sessions.py list [--sessions-dir sessions]
    python scripts/compare_sessions.py compare --pairs pairs.csv [--sessions-dir sessions]
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Iterator, Optional

READ_TOOLS = ("read_file",)
GREP_TOOLS = ("search_grep",)
LIST_TOOLS = ("list_directory",)


@dataclass
class Segment:
    session_id: str
    index: int  # 1-based within the session file
    events: list[dict[str, Any]] = field(default_factory=list)

    @property
    def key(self) -> str:
        return f"{self.session_id}#{self.index}"

    @property
    def request(self) -> str:
        for event in self.events:
            if event.get("type") == "session.started":
                return str((event.get("data") or {}).get("request") or "")
        return ""

    @property
    def ts(self) -> str:
        return str(self.events[0].get("ts", "")) if self.events else ""


def _read_events(path: Path) -> Iterator[dict[str, Any]]:
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            try:
                event = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(event, dict):
                yield event


def split_segments(session_id: str, events: Iterable[dict[str, Any]]) -> list[Segment]:
    """Split one session file's events into run segments."""
    segments: list[Segment] = []
    current: Optional[Segment] = None

    def open_segment() -> Segment:
        seg = Segment(session_id=session_id, index=len(segments) + 1)
        segments.append(seg)
        return seg

    for event in events:
        kind = event.get("type")
        if kind == "session.started":
            # A new session.started always starts a new segment, even if the
            # previous one never reached mission.complete.
            current = open_segment()
        elif current is None:
            current = open_segment()
        current.events.append(event)
        if kind == "mission.complete":
            current = None
    return segments


def load_segments(sessions_dir: Path) -> dict[str, Segment]:
    result: dict[str, Segment] = {}
    if not sessions_dir.is_dir():
        return result
    for events_path in sorted(sessions_dir.glob("*/events.jsonl")):
        session_id = events_path.parent.name
        for seg in split_segments(session_id, _read_events(events_path)):
            result[seg.key] = seg
    return result


def segment_metrics(events: Iterable[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate one run segment. Pure function over event dicts."""
    m: dict[str, Any] = {
        "status": "unknown",
        "model": "",
        "llm_calls": 0,
        "prompt_tokens": 0,
        "generated_tokens": 0,
        "llm_seconds": 0.0,
        "prefill_seconds": 0.0,
        "elapsed_seconds": 0.0,
        "milestones_passed": 0,
        "milestones_total": 0,
        "estimated_calls": 0,
        "models_used": set(),
        "tool_calls": 0,
        "tool_calls_by_name": {},
        "reads_without_limit": 0,
        "reads_with_offset": 0,
        "role_tokens": {},
    }
    for event in events:
        kind = event.get("type")
        data = event.get("data") or {}
        if kind == "session.started":
            m["model"] = str(data.get("model") or m["model"])
        elif kind == "llm.call":
            role = str(data.get("role") or "unknown")
            prompt = int(data.get("tokens_prompt") or 0)
            generated = int(data.get("tokens_generated") or 0)
            m["llm_calls"] += 1
            m["prompt_tokens"] += prompt
            m["generated_tokens"] += generated
            m["llm_seconds"] += float(data.get("total_ms") or 0) / 1000.0
            m["prefill_seconds"] += float(data.get("prefill_ms") or 0) / 1000.0
            if data.get("tokens_estimated"):
                m["estimated_calls"] += 1
            if data.get("model_used"):
                m["models_used"].add(str(data["model_used"]))
            bucket = m["role_tokens"].setdefault(role, {"calls": 0, "prompt": 0, "generated": 0})
            bucket["calls"] += 1
            bucket["prompt"] += prompt
            bucket["generated"] += generated
        elif kind == "tool.called":
            name = str(data.get("tool") or "unknown")
            m["tool_calls"] += 1
            m["tool_calls_by_name"][name] = m["tool_calls_by_name"].get(name, 0) + 1
            if name in READ_TOOLS:
                keys = set(data.get("args_keys") or [])
                if "limit" not in keys:
                    m["reads_without_limit"] += 1
                if "offset" in keys:
                    m["reads_with_offset"] += 1
        elif kind == "mission.complete":
            m["status"] = str(data.get("status") or "unknown")
            m["milestones_passed"] = int(data.get("milestones_passed") or 0)
            m["milestones_total"] = int(data.get("milestones_total") or 0)
            m["elapsed_seconds"] = float(data.get("total_elapsed_ms") or 0) / 1000.0
    m["models_used"] = sorted(m["models_used"])
    return m


def group_tool_counts(by_name: dict[str, int]) -> dict[str, int]:
    return {
        "read_file": sum(by_name.get(n, 0) for n in READ_TOOLS),
        "search_grep": sum(by_name.get(n, 0) for n in GREP_TOOLS),
        "list_directory": sum(by_name.get(n, 0) for n in LIST_TOOLS),
        "other": sum(
            count for name, count in by_name.items()
            if name not in READ_TOOLS + GREP_TOOLS + LIST_TOOLS
        ),
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _cmd_list(args: argparse.Namespace) -> int:
    segments = load_segments(Path(args.sessions_dir))
    if not segments:
        print(f"No run segments found under {args.sessions_dir}")
        return 1
    for key, seg in segments.items():
        metrics = segment_metrics(seg.events)
        print(
            f"{key}  {seg.ts}  {metrics['model'] or '-'}  "
            f"{metrics['status']}  {seg.request[:80]!r}"
        )
    return 0


def _pct(base: float, cand: float) -> str:
    if base == 0:
        return "n/a" if cand == 0 else "+inf"
    return f"{(cand - base) / base * 100:+.1f}%"


def _cmd_compare(args: argparse.Namespace) -> int:
    segments = load_segments(Path(args.sessions_dir))
    pairs_path = Path(args.pairs)
    with pairs_path.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        print("pairs file has no rows")
        return 1

    rows_out: list[tuple[str, dict[str, Any], dict[str, Any]]] = []
    warnings: list[str] = []
    for row in rows:
        task = row.get("task", "")
        base_seg = segments.get(row.get("baseline", ""))
        cand_seg = segments.get(row.get("candidate", ""))
        if base_seg is None or cand_seg is None:
            print(f"Missing segment for task '{task}': baseline={row.get('baseline')} "
                  f"candidate={row.get('candidate')}")
            return 1
        base = segment_metrics(base_seg.events)
        cand = segment_metrics(cand_seg.events)
        if base["models_used"] != cand["models_used"]:
            warnings.append(f"{task}: models differ ({base['models_used']} vs {cand['models_used']})")
        if base["estimated_calls"] or cand["estimated_calls"]:
            warnings.append(
                f"{task}: estimated token counts (baseline {base['estimated_calls']}, "
                f"candidate {cand['estimated_calls']})"
            )
        rows_out.append((task, base, cand))

    print("## Per task\n")
    print("| Task | Metric | Baseline | Candidate | Delta |")
    print("|---|---|---|---|---|")
    totals = {"prompt": [0, 0], "generated": [0, 0], "llm_seconds": [0.0, 0.0],
              "elapsed": [0.0, 0.0], "tool_calls": [0, 0], "reads_without_limit": [0, 0]}
    for task, base, cand in rows_out:
        metric_rows = [
            ("status", base["status"], cand["status"], ""),
            ("milestones passed", f"{base['milestones_passed']}/{base['milestones_total']}",
             f"{cand['milestones_passed']}/{cand['milestones_total']}", ""),
            ("LLM calls", base["llm_calls"], cand["llm_calls"], _pct(base["llm_calls"], cand["llm_calls"])),
            ("prompt tokens", base["prompt_tokens"], cand["prompt_tokens"],
             _pct(base["prompt_tokens"], cand["prompt_tokens"])),
            ("generated tokens", base["generated_tokens"], cand["generated_tokens"],
             _pct(base["generated_tokens"], cand["generated_tokens"])),
            ("LLM seconds", f"{base['llm_seconds']:.1f}", f"{cand['llm_seconds']:.1f}",
             _pct(base["llm_seconds"], cand["llm_seconds"])),
            ("elapsed seconds", f"{base['elapsed_seconds']:.1f}", f"{cand['elapsed_seconds']:.1f}",
             _pct(base["elapsed_seconds"], cand["elapsed_seconds"])),
            ("tool calls", base["tool_calls"], cand["tool_calls"],
             _pct(base["tool_calls"], cand["tool_calls"])),
            ("reads without limit", base["reads_without_limit"], cand["reads_without_limit"],
             _pct(base["reads_without_limit"], cand["reads_without_limit"])),
        ]
        for name, b, c, delta in metric_rows:
            print(f"| {task} | {name} | {b} | {c} | {delta} |")
        for role in sorted(set(base["role_tokens"]) | set(cand["role_tokens"])):
            bt = base["role_tokens"].get(role, {"prompt": 0})
            ct = cand["role_tokens"].get(role, {"prompt": 0})
            print(f"| {task} | prompt tokens ({role}) | {bt['prompt']} | {ct['prompt']} "
                  f"| {_pct(bt['prompt'], ct['prompt'])} |")
        b_tools = group_tool_counts(base["tool_calls_by_name"])
        c_tools = group_tool_counts(cand["tool_calls_by_name"])
        for name in ("read_file", "search_grep", "list_directory", "other"):
            print(f"| {task} | calls: {name} | {b_tools[name]} | {c_tools[name]} "
                  f"| {_pct(b_tools[name], c_tools[name])} |")
        totals["prompt"][0] += base["prompt_tokens"]
        totals["prompt"][1] += cand["prompt_tokens"]
        totals["generated"][0] += base["generated_tokens"]
        totals["generated"][1] += cand["generated_tokens"]
        totals["llm_seconds"][0] += base["llm_seconds"]
        totals["llm_seconds"][1] += cand["llm_seconds"]
        totals["elapsed"][0] += base["elapsed_seconds"]
        totals["elapsed"][1] += cand["elapsed_seconds"]
        totals["tool_calls"][0] += base["tool_calls"]
        totals["tool_calls"][1] += cand["tool_calls"]
        totals["reads_without_limit"][0] += base["reads_without_limit"]
        totals["reads_without_limit"][1] += cand["reads_without_limit"]

    print("\n## Totals\n")
    print("| Metric | Baseline | Candidate | Delta |")
    print("|---|---|---|---|")
    for name, (b, c) in totals.items():
        fmt = (lambda v: f"{v:.1f}") if isinstance(b, float) else (lambda v: str(v))
        print(f"| {name} | {fmt(b)} | {fmt(c)} | {_pct(b, c)} |")

    if warnings:
        print("\n## Warnings\n")
        for warning in warnings:
            print(f"- {warning}")
    return 0


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--sessions-dir", default="sessions")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("list", help="list run segments")
    compare = sub.add_parser("compare", help="compare baseline/candidate pairs")
    compare.add_argument("--pairs", required=True, help="CSV with header task,baseline,candidate")
    args = parser.parse_args(argv)
    if args.command == "list":
        return _cmd_list(args)
    return _cmd_compare(args)


if __name__ == "__main__":
    sys.exit(main())
