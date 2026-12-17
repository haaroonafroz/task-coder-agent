# Context benchmarks

Use these checks for changes to history retention, source delivery or inference settings.
Run commands from the repository root. Keep benchmark logs local. A real session may contain
prompts, paths and source excerpts.

## Offline regression check

```bash
.venv/bin/python -m scripts.replay_context
.venv/bin/python -m pytest -q tests/test_compare_sessions.py
```

The replay uses temporary copies of a generated 550-line Python file, default settings,
the real reviewer and worker loops, and scripted model replies. The tool calls, file edits,
history trimming, retry and read ledger are real. No provider is contacted by default.
Add `--output experiments/outputs/cm03/offline` to save a new session directory.
An existing directory is never overwritten. The three segments are numbered in the order below.

| Scenario | Calls | What to check | Observed before the history and ledger fixes |
|---|---:|---|---|
| review | 12 | Eleven distinct 50-line reads and a final clean review | Shared leading messages fall from 13 on call 8 to 1 on call 9 |
| retry | 4 | Worker reads, completes, resumes with a validator rejection and rereads | The second attempt returns the same block again |
| edit | 6 | Read 1–50, overlap 26–75, repeat, patch line 40, reread, finish | One repeat suppressed. The final read contains the edited value |

With enough prompt capacity, the review replay should now share 15 messages
on call 9 and 21 on call 12. The offline replay checks append-only behavior
with scripted replies. Provider budget checks and eviction are exercised by
the small-window tests in `tests/agents/test_read_ledger.py` and
`tests/test_llm_providers.py`.

With visible line tracking enabled, the retry should suppress the second
unchanged read. In the edit replay the second read should report 25
`visible_lines` and 25 `new_lines` in its `tool.result` event. The third read
should reuse all 50 lines and the read after the edit should return all 50
again. These counts describe the rendered block at tool execution time.
A subsequent history cut can restore source before the model call.

The pass condition checks the scripted outcome, tool success and resulting file.
The edit scenario also checks the updated source reached the worker. Compare shared
messages and duplicates to see whether a change improved reuse. The prefix metric counts
identical leading conversation messages excluding the system prompt. It does not measure KV hits.
A tilde marks a character-based prompt estimate. Unavailable measurements are shown as `n/a`.

## Live A/B protocol

1. Choose one task. Record baseline and candidate harness commits separately. Pin the target
   workspace to the same clean revision and identical file contents. For a real mission,
   reset the workspace, session history, memory and starting inputs between repetitions.
   Use the same user request, route, validation tests and known expected outcome.
2. Hold the model weights and quantization, inference server build and flags, hardware,
   chat template, context size, role sampling, thinking mode, seed, tool limits and server load
   fixed. Use a single named provider with no intervening clients. Record the one change under test.
3. For each cold run, start with an empty server cache, including persisted prompt caches.
   For a warm run, start empty and perform the same unmeasured priming sequence before
   each measurement. Keep slot assignment and priming identical. The cache-state option labels
   the starting state only. It never resets or warms the server. If the state is unknown,
   use normal session logs and leave that field blank.
4. Alternate baseline and candidate runs several times per condition. Use unique output
   directories for every repetition. Compare distributions and median wall time within
   each condition. Keep cold and warm runs separate.

### Probe a fixed sequence of prompts

The following opt-in command sends the synthetic task and harness prompts to your configured
provider. It may incur provider charges. Each call requests one output token and discards the
reply before executing the next fixed action. This isolates prompt processing from variable
model decisions. Check that the selected server supports one-token requests. A server may
return no content delta, in which case TTFT is unavailable.

```bash
ROOT=experiments/outputs/cm03
.venv/bin/python -m scripts.replay_context --scenario review --provider local \
  --cache-state cold --output "$ROOT/base-cold"
# Switch to the candidate harness revision, restore the same cold starting state, then run
.venv/bin/python -m scripts.replay_context --scenario review --provider local \
  --cache-state cold --output "$ROOT/candidate-cold"
```

Use a shared absolute ROOT if the checkouts differ. Run `retry` and `edit` separately.
The replay records the fixture revision, runtime settings digest, seed and role sampling,
and starting cache state. Record the exact server build and template fingerprint in
a companion CSV. Replace the sample identifiers below with your actual values.

```bash
printf 'task,baseline,candidate\nreview,base-cold#1,candidate-cold#1\n' > "$ROOT/pairs.csv"
printf 'segment,server_build,template\nbase-cold#1,build-A,template-A\ncandidate-cold#1,build-A,template-A\n' > "$ROOT/conditions.csv"
.venv/bin/python scripts/compare_sessions.py compare --sessions-dir "$ROOT" \
  --pairs "$ROOT/pairs.csv" --metadata "$ROOT/conditions.csv" --calls
```

### Confirm real task quality

Run the task normally through the harness on both revisions with the same controls.
A passed scripted probe establishes that the fixture ran correctly. Only unscripted
runs can show whether review findings and completed work are still correct.

```bash
.venv/bin/python scripts/compare_sessions.py list --sessions-dir sessions
.venv/bin/python scripts/compare_sessions.py show 'SESSION_ID#1' --sessions-dir sessions
```

Use the same pairs CSV format with the real session IDs. For normal logs the optional
metadata CSV can supply all six comparison fields. Use a digest of non-secret settings.
The revision identifies the **target workspace**. The harness commits are expected to differ.

```csv
segment,workspace_revision,cache_state,settings_id,server_build,template,sampling
base#1,abc123,cold,config-A,build-A,template-A,seed42-temp0.3
candidate#1,abc123,cold,config-A,build-A,template-A,seed42-temp0.3
```

Known mismatches remain visible in the per-task report and are excluded from totals.
Missing controls are flagged as unverified. Check warnings before interpreting results.
A conflicting metadata override is rejected. Compare one model and one configuration per report.

## Reading the results

- Cache share is the sum of cached tokens divided by the sum of prompt tokens on eligible
  calls. Coverage is eligible calls divided by all calls. A measured zero counts. Missing,
  estimated, out-of-range or inconsistent counts cannot establish a cache hit rate.
  Estimating only the completion leaves measured prompt counts usable.
- TTFT is the client time to the first reasoning or text delta. Historical events use
  `prefill_ms` as a proxy only when `ttft_ms` is absent. Server prompt time comes from
  server measurements. Each timing and fresh-token sum has its own coverage.
- Each tool result is attributed to the preceding serial model call. Duplicates include
  explicit unchanged stubs and repeated fingerprints of the same resolved file, range
  and contents within a role, phase and milestone. Suppressed reads are a subset.
  Overlapping ranges alone are insufficient evidence of duplicates. Older events may lack
  fingerprints. The diagnostic adds a digest without adding file contents to the event.
- In the PR, report status, tests, milestones or expected findings, elapsed time,
  fresh tokens, cache share and coverage, TTFT, server prompt time, duplicate reads and
  suppressed reads. Investigate regressions in correctness even when latency improves.
  Avoid comparing partial sums with different coverage as if they were complete.
