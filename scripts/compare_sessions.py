#!/usr/bin/env python3
"""Compare run segments in ``sessions/<id>/events.jsonl`` (baseline vs candidate).

Only llm.call records count. Older logs without cache counters show n/a.
A segment runs from session.started to mission.complete or the next start.

Usage:
    python scripts/compare_sessions.py list
    python scripts/compare_sessions.py show 'session#1'
    python scripts/compare_sessions.py compare --pairs pairs.csv [--calls]
    Add --sessions-dir PATH before or after the subcommand.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Iterator, Optional

CONDITIONS = ("workspace_revision", "cache_state", "settings_id", "server_build", "template", "sampling")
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


def _measured(data: dict[str, Any], key: str) -> Optional[int]:
    """Accept reported or exactly derived counts. Older estimates lack per-field sources."""
    value = data.get(key)
    source = data.get(key + "_source")
    if type(value) is not int or value < 0 or source == "estimated":
        return None
    if key == "tokens_prompt" and data.get("tokens_estimated") and not source:
        return None
    return value


def _ms(value: Any) -> Optional[float]:
    if type(value) in (int, float) and value >= 0 and math.isfinite(value):
        return value
    return None


def _call_metrics(data: dict[str, Any]) -> dict[str, Any]:
    prompt = _measured(data, "tokens_prompt")
    cached = _measured(data, "tokens_cached")
    fresh = _measured(data, "tokens_prefill")
    comparable = (
        prompt is not None and prompt > 0 and cached is not None and cached <= prompt
        and (fresh is None or cached + fresh == prompt)
    )
    return {
        "role": data.get("role", "unknown"),
        "prompt": data.get("tokens_prompt"), "estimated": prompt is None,
        "cached": cached, "fresh": fresh, "comparable": comparable,
        # Explicit null means no first delta. Only old events lack the field.
        "ttft": _ms(data.get("ttft_ms", data.get("prefill_ms"))),
        "server": _ms(data.get("server_prompt_ms")),
        "reads": 0, "duplicates": 0, "suppressed": 0, "tracked": 0,
    }


def cache_summary(calls: Iterable[dict[str, Any]]) -> dict[str, Any]:
    measured = [call for call in calls if call["comparable"]]
    prompt = sum(call["prompt"] for call in measured)
    cached = sum(call["cached"] for call in measured)
    return {
        "measured_calls": len(measured),
        "measured_prompt": prompt,
        "cached_tokens": cached if measured else None,
        "cache_share": cached / prompt if prompt else None,
    }


def segment_metrics(events: Iterable[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate one run segment. Pure function over event dicts."""
    m: dict[str, Any] = {
        "status": "unknown",
        "calls": [],
        "metadata": {},
        "review": None,
        "elapsed_seconds": None,
        "model": "",
        "llm_calls": 0,
        "prompt_tokens": 0,
        "generated_tokens": 0,
        "llm_seconds": 0.0,
        "prefill_seconds": 0.0,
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
    seen_reads = set()
    prefix = None
    for event in events:
        kind = event.get("type")
        data = event.get("data") or {}
        if kind == "session.started":
            m["model"] = str(data.get("model") or m["model"])
            m["metadata"] = {key: str(data[key]) for key in CONDITIONS if data.get(key) is not None}
        elif kind == "benchmark.prompt":
            prefix = data.get("prefix_messages")
        elif kind == "llm.call":
            m["calls"].append(_call_metrics(data))
            m["calls"][-1]["prefix"] = prefix
            prefix = None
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
        elif kind == "tool.result" and data.get("tool") in ("read_file", "read_symbol"):
            if not m["calls"] or not data.get("success"):
                continue
            # The harness is serial. Each batch follows the call that requested it.
            call = m["calls"][-1]
            call["reads"] += 1
            if data.get("unchanged"):
                call["tracked"] += 1
                call["duplicates"] += 1
                call["suppressed"] += 1
            elif data.get("read_fingerprint"):
                key = (call["role"], data.get("phase"), data.get("milestone_id"), data["read_fingerprint"])
                call["tracked"] += 1
                call["duplicates"] += int(key in seen_reads)
                seen_reads.add(key)
        elif kind == "review.completed":
            m["review"] = f"{data.get('verdict', 'unknown')} ({data.get('actionable_findings', '?')} actionable)"
        elif kind == "mission.complete":
            m["status"] = str(data.get("status") or "unknown")
            m["milestones_passed"] = int(data.get("milestones_passed") or 0)
            m["milestones_total"] = int(data.get("milestones_total") or 0)
            elapsed = _ms(data.get("total_elapsed_ms"))
            m["elapsed_seconds"] = elapsed / 1000 if elapsed is not None else None
    if m["metadata"].get("cache_state") == "offline":
        m["llm_seconds"] = m["generated_tokens"] = None
    m.update(cache_summary(m["calls"]))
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


def _fmt(value: Any) -> str:
    if value is None:
        return "n/a"
    return f"{value:.2f}" if isinstance(value, float) else str(value)


def _share(m: dict[str, Any]) -> str:
    return f"{m['cache_share']:.2%}" if m["cache_share"] is not None else "n/a"


def _coverage(m: dict[str, Any]) -> str:
    return f"{m['measured_calls']}/{m['llm_calls']}"


def _read_counts(call: dict[str, Any]) -> str:
    if call["reads"] and not call["tracked"]:
        return "n/a"
    return f"{call['duplicates']} ({call['suppressed']} suppressed)"


def print_calls(title: str, m: dict[str, Any]) -> None:
    print(f"\n## {title} — {m['status']}\n")
    print(f"Cache share {_share(m)} over {_coverage(m)} calls. "
          f"Elapsed {_fmt(m['elapsed_seconds'])} s. Review {m['review'] or 'n/a'}.\n")
    print("| Call | Role | Prompt | Cached | Fresh | TTFT ms | Server prompt ms | "
          "Reads tracked/total | Duplicates | Shared messages |")
    print("|---:|---|---:|---:|---:|---:|---:|---:|---|---:|")
    for n, call in enumerate(m["calls"], 1):
        prompt = _fmt(call["prompt"])
        if call["estimated"] and call["prompt"] is not None:
            prompt = "~" + prompt
        cells = [n, call["role"], prompt, call["cached"], call["fresh"], call["ttft"],
                 call["server"], f"{call['tracked']}/{call['reads']}", _read_counts(call), call["prefix"]]
        print("| " + " | ".join(map(_fmt, cells)) + " |")


def _telemetry_rows(calls: list[dict[str, Any]]) -> dict[str, Any]:
    summary = cache_summary(calls)
    reads = {key: sum(c[key] for c in calls) for key in ("reads", "tracked", "duplicates", "suppressed")}
    rows = {
        "cache share": _share(summary),
        "cache coverage": f"{summary['measured_calls']}/{len(calls)}",
        "measured prompt tokens": summary["measured_prompt"] or None,
        "cached tokens": summary["cached_tokens"],
        "read coverage": f"{reads['tracked']}/{reads['reads']}",
        "duplicate reads": _read_counts(reads),
    }
    for key, label in (("fresh", "fresh tokens"), ("ttft", "TTFT ms"), ("server", "server prompt ms")):
        values = [c[key] for c in calls if c[key] is not None]
        rows[label] = sum(values) if values else None
        rows[label + " coverage"] = f"{len(values)}/{len(calls)}"
    return rows


def _rows(m: dict[str, Any]) -> dict[str, Any]:
    rows = {
        "status": m["status"], "review": m["review"],
        "milestones passed": f"{m['milestones_passed']}/{m['milestones_total']}",
        "LLM calls": m["llm_calls"], "prompt tokens": m["prompt_tokens"],
        "generated tokens": m["generated_tokens"],
        "LLM seconds": m["llm_seconds"], "elapsed seconds": m["elapsed_seconds"],
        "tool calls": m["tool_calls"], "reads without limit": m["reads_without_limit"],
        **_telemetry_rows(m["calls"]),
    }
    rows.update({f"prompt tokens ({role})": val["prompt"] for role, val in m["role_tokens"].items()})
    rows.update({f"calls: {name}": val for name, val in group_tool_counts(m["tool_calls_by_name"]).items()})
    return rows


def _delta(b: Any, c: Any) -> str:
    return _pct(b, c) if isinstance(b, (float, int)) and isinstance(c, (float, int)) else ""


def _cmd_compare(args: argparse.Namespace) -> int:
    segments = load_segments(Path(args.sessions_dir))
    with Path(args.pairs).open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        print("pairs file has no rows")
        return 1
    metadata = {}
    if args.metadata:
        with Path(args.metadata).open(encoding="utf-8", newline="") as handle:
            for entry in csv.DictReader(handle):
                key = entry.get("segment")
                if key not in segments or key in metadata:
                    print(f"Unknown or duplicate metadata segment: {key}")
                    return 1
                metadata[key] = {k: entry[k] for k in CONDITIONS if entry.get(k)}

    pairs = []
    warnings = []
    for row in rows:
        task = row.get("task", "")
        left = segments.get(row.get("baseline", ""))
        right = segments.get(row.get("candidate", ""))
        if left is None or right is None:
            print(f"Missing segment for task '{task}': baseline={row.get('baseline')} "
                  f"candidate={row.get('candidate')}")
            return 1
        base, cand = segment_metrics(left.events), segment_metrics(right.events)
        for seg, metrics in ((left, base), (right, cand)):
            for key, value in metadata.get(seg.key, {}).items():
                recorded = metrics["metadata"].get(key)
                if recorded and recorded != value:
                    print(f"{seg.key}: conflicting {key} in metadata and session log")
                    return 1
                metrics["metadata"][key] = value
        models = [m["models_used"] or [m["model"]] for m in (base, cand)]
        mismatches = []
        if models[0] != models[1] or len(models[0]) > 1:
            mismatches.append(f"models differ or are mixed ({models[0]} vs {models[1]})")
        if left.request != right.request:
            mismatches.append("requests differ")
        missing = [] if all(models[0]) and all(models[1]) else ["model"]
        for field in CONDITIONS:
            b, c = base["metadata"].get(field), cand["metadata"].get(field)
            if not b or not c:
                missing.append(field)
            elif b != c:
                mismatches.append(f"{field} differs ({b} vs {c})")
        if missing:
            warnings.append(f"{task}: unverified {', '.join(missing)}")
        if mismatches:
            warnings.append(f"{task}: {'; '.join(mismatches)}. Excluded from totals.")
        if base["estimated_calls"] or cand["estimated_calls"]:
            warnings.append(f"{task}: estimated token counts (baseline {base['estimated_calls']}, "
                            f"candidate {cand['estimated_calls']})")
        pairs.append((task, base, cand, not mismatches))

    print("## Per task\n")
    print("| Task | Metric | Baseline | Candidate | Delta |")
    print("|---|---|---|---|---|")
    groups = {}
    for task, base, cand, compatible in pairs:
        b_rows, c_rows = _rows(base), _rows(cand)
        for name in dict.fromkeys([*b_rows, *c_rows]):
            b, c = b_rows.get(name, 0), c_rows.get(name, 0)
            coverage = "cache coverage" if name in ("cached tokens", "measured prompt tokens") else name + " coverage"
            complete = all(
                coverage not in rows or rows[coverage] == f"{rows['LLM calls']}/{rows['LLM calls']}"
                for rows in (b_rows, c_rows)
            )
            delta = _delta(b, c) if compatible and complete else ""
            print(f"| {task} | {name} | {_fmt(b)} | {_fmt(c)} | {delta} |")
        if compatible:
            state = base["metadata"].get("cache_state")
            if not state or state != cand["metadata"].get("cache_state"):
                state = "unverified"
            model = ", ".join(base["models_used"]) or base["model"] or "unknown"
            controls = tuple(
                (base["metadata"].get(k) or "?") if base["metadata"].get(k) == cand["metadata"].get(k) else "?"
                for k in ("settings_id", "server_build", "template", "sampling")
            )
            groups.setdefault((state, model, controls), []).append((base, cand))

    print("\n## Totals\n")
    if not groups:
        print("No matching pairs.")
    for (state, model, controls), group in groups.items():
        print(f"### Cache state — {state} · {model}\n")
        print("Settings, server, template, sampling — " + ", ".join(map(str, controls)) + "\n")
        print("| Metric | Baseline | Candidate | Delta |")
        print("|---|---|---|---|")
        for key in ("prompt_tokens", "generated_tokens", "llm_seconds", "elapsed_seconds",
                    "tool_calls", "reads_without_limit"):
            values = [[pair[i][key] for pair in group] for i in (0, 1)]
            b, c = [sum(v) if None not in v else None for v in values]
            print(f"| {key} | {_fmt(b)} | {_fmt(c)} | {_delta(b, c)} |")
        calls = [[c for pair in group for c in pair[i]["calls"]] for i in (0, 1)]
        baseline, candidate = map(_telemetry_rows, calls)
        for label, value in baseline.items():
            print(f"| {label} | {_fmt(value)} | {_fmt(candidate[label])} | |")
        print()
    if warnings:
        print("\n## Warnings\n")
        for warning in warnings:
            print(f"- {warning}")
    if args.calls:
        for task, base, cand, _ in pairs:
            print_calls(task + " baseline", base)
            print_calls(task + " candidate", cand)
    return 0


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--sessions-dir", default="sessions")
    sub = parser.add_subparsers(dest="command", required=True)
    listing = sub.add_parser("list", help="list run segments")
    show = sub.add_parser("show", help="show per-call metrics for a segment")
    show.add_argument("segment")
    compare = sub.add_parser("compare", help="compare baseline/candidate pairs")
    for cmd in (listing, show, compare):
        cmd.add_argument("--sessions-dir", default=argparse.SUPPRESS)
    compare.add_argument("--pairs", required=True, help="CSV with header task,baseline,candidate")
    compare.add_argument("--metadata", help="optional segment conditions CSV (see docs/context-benchmarks.md)")
    compare.add_argument("--calls", action="store_true", help="append both per-call tables")
    args = parser.parse_args(argv)
    if args.command == "list":
        return _cmd_list(args)
    if args.command == "show":
        seg = load_segments(Path(args.sessions_dir)).get(args.segment)
        if seg is None:
            parser.error(f"Missing segment: {args.segment}")
        print_calls(seg.key, segment_metrics(seg.events))
        return 0
    return _cmd_compare(args)


if __name__ == "__main__":
    sys.exit(main())
