"""Run fixed actions through the real agent loops. Offline unless --provider is set.

Run from the repository root with python -m scripts.replay_context.
See docs/context-benchmarks.md for the live protocol.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from contextlib import redirect_stdout
from itertools import takewhile
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

from scripts.compare_sessions import print_calls, segment_metrics, split_segments
from src.agents import code_review, worker
from src.events import EventEmitter
from src.llm_client import call_llm
from src.settings import MissionsSettings, get_settings
from src.tools import file_ops, paths

SOURCE = "".join(f"value_{i} = {i}\n" for i in range(1, 551))
BEFORE, AFTER = "value_40 = 40", "value_40 = -1"
DONE = {"status": "complete", "summary": "Done"}
TASKS = {
    "review": "Review the sequence of assignments in sample.py.",
    "retry": "Check the first 50 assignments in sample.py.",
    "edit": "Change the fortieth assignment in sample.py to minus one.",
}


def read(start):
    return {"tool": "read_file", "args": {"file_path": "sample.py", "offset": start, "limit": 50}}


def actions(name):
    if name == "review":
        return [read(i) for i in range(1, 551, 50)] + [
            {"action": "review", "report": {"verdict": "clean", "summary": "No defects.", "findings": []}}
        ]
    if name == "retry":
        return [read(1), DONE, read(1), DONE]
    edit = {
        "tool": "patch_file",
        "args": {"file_path": "sample.py", "search_string": BEFORE, "replace_string": AFTER},
    }
    return [read(1), read(26), read(26), edit, read(26), DONE]


def run_scenario(name, root, emitter, provider=None, cache_state="offline"):
    """Drive a fixed transcript. Provider output is never executed as an action."""
    source = root / "sample.py"
    source.write_text(SOURCE, encoding="utf-8")
    task = TASKS[name]
    model = provider or "offline"
    script = actions(name)
    prompts = []
    settings = get_settings()
    role = settings.roles.reviewer if name == "review" else settings.roles.worker
    sampling = (
        f"{settings.llm.seed}/{role.temperature}/{role.top_p}/{role.thinking}/{role.thinking_enabled}"
    )
    emitter.emit(
        "session.started",
        request=task,
        model=model,
        cache_state=cache_state,
        sampling=sampling,
        settings_id=hashlib.sha256(settings.runtime.model_dump_json().encode()).hexdigest()[:16],
        workspace_revision=hashlib.sha256(SOURCE.encode()).hexdigest()[:16],
    )
    start = time.perf_counter()

    def scripted_call(**kwargs):
        # Normalize the temporary path so successive runs have identical inputs.
        messages = [
            dict(m, content=m["content"].replace(str(root), "/workspace")) for m in kwargs["messages"]
        ]
        previous = prompts[-1] if prompts else []
        shared = sum(1 for _ in takewhile(lambda p: p[0] == p[1], zip(previous, messages)))
        emitter.emit("benchmark.prompt", prefix_messages=shared)
        response = json.dumps(script[len(prompts)])
        prompts.append(messages)
        if provider:
            # One token probes the actual prompt. Discard its content and follow the script.
            call_llm(**dict(kwargs, messages=messages, max_tokens=1))
        else:
            chars = len(kwargs["system_prompt"]) + sum(len(m["content"]) for m in messages)
            emitter.emit(
                "llm.call",
                role=kwargs["role"],
                model_used=model,
                tokens_prompt=chars // 4,
                tokens_prompt_source="estimated",
                tokens_estimated=True,
            )
        return SimpleNamespace(text=response)

    module = code_review if name == "review" else worker
    with patch.object(module, "call_llm", scripted_call):
        if name == "review":
            report = code_review.run_code_review(
                user_request=task,
                workspace_root=root,
                model=model,
                emitter=emitter,
            )
            ok = report.verdict == "clean" and report.tool_calls == 11
        else:
            milestone = {
                "id": "M1",
                "title": task,
                "target_files": ["sample.py"],
                "validation_profile": "structural",
                "acceptance_criteria": [task],
            }
            args = dict(
                milestone=milestone,
                plan={"title": task},
                curated_tools_md="",
                model=model,
                memory=None,
                initial_tool_names={"read_file", "patch_file"},
                emitter=emitter,
            )
            result = worker.run_worker(**args, error_feedback=None, retry_count=0)
            ok = result["status"] == "complete"
            if name == "retry":
                retry = worker.run_worker(
                    **args,
                    error_feedback="Check the sequence again.",
                    retry_count=1,
                    prior_conversation=result["conversation"],
                )
                ok = ok and retry["status"] == "complete" and "RETRY" in prompts[2][-1]["content"]
            else:
                ok = ok and AFTER in prompts[-1][-1]["content"]
    elapsed = (time.perf_counter() - start) * 1000 if provider else None
    expected = SOURCE.replace(BEFORE, AFTER) if name == "edit" else SOURCE
    ok = ok and source.read_text(encoding="utf-8") == expected and len(prompts) == len(script)
    events = split_segments(emitter.session_id, emitter.history())[-1].events
    tools = [e["data"] for e in events if e["type"] == "tool.result"]
    ok = ok and len(tools) == sum("tool" in a for a in script) and all(t["success"] for t in tools)
    events.append(
        emitter.emit("mission.complete", status="passed" if ok else "failed", total_elapsed_ms=elapsed)
    )
    return segment_metrics(events)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenario", choices=TASKS, help="default: all three offline scenarios")
    parser.add_argument("--output", type=Path, help="new directory for the run's session logs")
    parser.add_argument("--provider", help="explicitly send fixture prompts to this configured provider")
    parser.add_argument(
        "--cache-state", choices=("cold", "warm"), help="actual starting state set externally"
    )
    args = parser.parse_args(argv)
    if args.provider:
        if not args.cache_state or not args.scenario or args.provider == "auto":
            parser.error("live probes require a named provider, one --scenario and --cache-state")
        settings = get_settings().model_copy(deep=True)
        provider = settings.provider(args.provider)
        if not provider or not provider.enabled:
            parser.error("provider must be configured and enabled")
    else:
        if args.cache_state:
            parser.error("--cache-state requires --provider")
        settings = MissionsSettings()
    settings.runtime.max_review_tool_calls = 12
    settings.runtime.worker_contract_autorun_max = 0
    if args.output:
        args.output.mkdir(parents=True, exist_ok=False)
    ok = True
    with patch("src.settings.store._SETTINGS", settings), TemporaryDirectory() as temp:
        log = (args.output or Path(temp) / "logs") / "events.jsonl"
        emitter = EventEmitter(log, log.parent.name)
        for name in ([args.scenario] if args.scenario else TASKS):
            root = Path(temp) / name
            root.mkdir()
            with patch.object(paths, "_workspace_root", root), redirect_stdout(sys.stderr):
                file_ops.begin_milestone_write_policy(["sample.py"])
                try:
                    metrics = run_scenario(
                        name, root, emitter, args.provider, args.cache_state or "offline"
                    )
                finally:
                    file_ops.clear_milestone_write_policy()
            print_calls(f"{name} ({args.cache_state or 'offline, estimated tokens'})", metrics)
            ok &= metrics["status"] == "passed"
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
