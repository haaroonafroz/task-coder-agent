# Implementation plan: context efficiency (Step 1) and code index (Step 2)

Audience: the implementing agent. Follow tasks **in order**. Each task is
small, has its own tests, and must leave the full test suite green before the
next task starts. Do not skip the "Done when" checks.

---

## 0. Ground rules (read first)

- Python env: always use `.venv/bin/python` (Python 3.10). Run tests with
  `.venv/bin/python -m pytest -q`. Before you start, the suite is
  `288 passed, 1 failed`; the one failure
  (`tests/test_ui_browser.py::test_browser_audit_captures_clean_local_page`)
  is pre-existing and environment-related. Ignore it; nothing else may fail.
- Work on a new branch: `git checkout -b context-efficiency`. The working tree
  has uncommitted work in `src/decision/`, `src/agents/escalation.py`,
  `src/agents/fix_verifier.py`, `src/agents/orchestrator.py`,
  `src/agents/validator.py`, `src/main.py`, `src/settings/schema.py`,
  `pyproject.toml`. **Do not revert, reformat, or rewrite any of it.** Only
  add the specific edits this plan asks for in those files.
- Never touch anything under `src/decision/`.
- Match the surrounding style: `from __future__ import annotations`, type
  hints, tool functions return plain dicts with a `"success"` key, module
  docstrings, lines ≤ 120 chars. Comments only where a constraint isn't
  obvious from the code.
- **Every behaviour change is behind a setting** (Task 1). With the setting
  off, behaviour must be identical to today. This is how we A/B against the
  baseline logs.
- New dependencies: only `networkx` (already installed transitively in
  `.venv`; add it to `requirements.txt`). Tree-sitter is optional (Task 8b)
  and must be guarded by `try: import ... except ImportError`.
- Commit after each task with message `context-efficiency: task N — <title>`.

### Files you will touch (overview)

| Area | Files |
|---|---|
| Settings | `src/settings/schema.py` |
| Measurement | `scripts/compare_sessions.py` (new), `tests/test_compare_sessions.py` (new) |
| Tool output rendering | `src/agents/tool_feedback.py` (new), `src/agents/tool_diagnostics.py`, `src/agents/worker.py`, `src/agents/orchestrator_explore.py`, `src/agents/code_review.py`, `src/agents/ask.py` |
| read_file / dedupe | `src/tools/file_ops.py`, `src/agents/read_ledger.py` (new) |
| search_grep | `src/tools/system_ops.py`, `src/tools/tool_contracts.py` |
| Tool docs | `config/skills.md`, `_EXPLORE_TOOLS_MD` in `orchestrator_explore.py`, `_TOOLS_MD` in `code_review.py`, tool docs in `ask.py` |
| Handoff | `config/orchestrator.md`, `src/agents/utils.py`, `src/agents/contracts.py`, `src/agents/worker.py` |
| Code index | `src/code_index/` (new package), `src/tools/code_nav.py` (new), `src/tools/__init__.py`, `src/main.py`, `pyproject.toml` (add packages) |

---

## Task 1 — Settings block

**Goal:** one place for all new toggles.

**Change** `src/settings/schema.py`: add above `RuntimeSettings`:

```python
class ContextSettings(BaseModel):
    """Token-efficiency features. Each flag off == pre-change behaviour."""

    text_tool_results: bool = True
    tool_result_max_chars: int = 4000
    read_file_dedupe: bool = True
    grep_default_max_results: int = 40
    grep_max_line_chars: int = 200
    context_refs_enabled: bool = True
    context_refs_prefetch: bool = False
    context_refs_prefetch_max_chars: int = 4000
    code_index_enabled: bool = True
    code_index_min_source_files: int = 30
    repo_map_tokens_orchestrator: int = 1000
    repo_map_tokens_worker: int = 800
```

and inside `RuntimeSettings` add `context: ContextSettings = Field(default_factory=ContextSettings)`
(next to `sandbox`). Access pattern everywhere: `get_settings().runtime.context.<flag>`.

**Tests:** extend `tests/test_settings_store.py` with one test: default
settings have `runtime.context.text_tool_results is True`, and a persisted
settings dict without a `context` key still loads.

**Done when:** suite green.

---

## Task 2 — Session comparison script (measurement first)

**Goal:** compare baseline sessions (old logs) against new sessions using only
fields present in **both**. Old `tool.called` events mostly have `args: null`
(only `args_keys`), so never rely on `args`.

**Log facts** (from `sessions/<id>/events.jsonl`, one JSON per line,
`{"ts", "type", "session_id", "data": {...}}`):
- `session.started`: `data.request`, `data.model`, `data.run_kind`, `data.workspace`
- `llm.call`: `data.role`, `data.tokens_prompt`, `data.tokens_generated`,
  `data.prefill_ms`, `data.decode_ms`, `data.total_ms`, `data.model_used`,
  `data.tokens_estimated`
- `tool.called`: `data.role`, `data.tool`, `data.args_keys`
- `mission.complete`: `data.status`, `data.milestones_passed`,
  `data.milestones_total`, `data.total_elapsed_ms`
- A session file can contain **several runs**. A run segment = events from one
  `session.started` up to and including the next `mission.complete` (or the
  next `session.started` / EOF if there is no `mission.complete`).

**New file** `scripts/compare_sessions.py` (stdlib only, argparse):
- `list [--sessions-dir sessions]` prints one line per run segment:
  `<session_id>#<n>  <ts>  <model>  <status>  <request[:80]>` (n is 1-based).
- `compare --pairs pairs.csv [--sessions-dir sessions]` where the CSV has the header
  `task,baseline,candidate` and each id is `<session_id>#<n>`.
- Metrics per run segment: LLM calls, prompt tokens, generated tokens,
  sum `total_ms` (LLM seconds), sum `prefill_ms`, `total_elapsed_ms`, status,
  milestones passed/total, tool calls total, tool calls per tool name
  (`read_file`, `search_grep`, `list_directory`, others summed), reads without
  `limit` in `args_keys`, the same token metrics broken down per role, and the
  count of `tokens_estimated` calls.
- Output: a Markdown table per task (baseline / candidate / delta %) and a
  totals table. Print a warning line when `model_used` differs between a pair
  or when either side has estimated tokens.
- Put the parsing in pure functions (`iter_segments(path)`,
  `segment_metrics(events)`) so they are testable.

**Tests** `tests/test_compare_sessions.py`: build a temporary `events.jsonl`
with two runs, check segment splitting, token sums, per-tool counts, and that
`args: null` events don't crash.

**Done when:** `.venv/bin/python scripts/compare_sessions.py list` works on the
real `sessions/` directory, and tests are green.

---

## Task 3 — Plain-text tool result rendering

**Problem:** `compact_tool_result` (`src/agents/tool_diagnostics.py`) does
`json.dumps(result, indent=2)[:4000]`. File content becomes an escaped JSON
string, gets cut mid-line with no marker, and `total_lines`/`end_line` (which
come after `content`) are cut off too. Each result also carries absolute
`path` and `cwd`, which are noise.

**New file** `src/agents/tool_feedback.py`:

```python
def render_tool_body(tool_name: str, result: dict[str, Any], *, limit: int | None = None) -> tuple[str, str]:
    """Return (fence_language, body) for one tool result."""

def render_tool_feedback(
    tool_name: str, result: dict[str, Any], *, limit: int | None = None, hint: str | None = None,
) -> str:
    """Full block: 'Tool result for `X`:\n```<lang>\n<body>\n```' (+ hint inside the fence)."""
```

Rules:
1. If `runtime.context.text_tool_results` is **False**, return exactly what
   happens today: `("json", compact_tool_result(result))`, and
   `render_tool_feedback` produces the exact old string, including the
   worker's hint placement (`result_text += f"\n\nHint: {hint}"` inside the
   fence).
2. `limit` defaults to `runtime.context.tool_result_max_chars`.
3. `read_file`, success → lang `text`. Body:
   ```
   <workspace_relative_path> L<start>-<end> of <total_lines>
   <raw content>
   [truncated — continue with read_file offset=<next_offset>]   # only if result["truncated"]
   ```
   If `result.get("unchanged")` (Task 5) → body is just `result["note"]`.
4. `search_grep`, success → lang `text`. Format is defined in Task 6; until
   then, render each match as `<file>:<line_no>: <text>`.
5. `list_directory`, success → lang `text`: `<count> entries` (and
   `(truncated)` if set), then the tree.
6. Everything else (other tools, and **all** failures) → lang `json`:
   `json.dumps(cleaned, separators=(",", ":"), default=str)`, where `cleaned`
   drops the keys `path` and `cwd` **only** for tools in
   `{"read_file", "write_file", "patch_file", "list_directory", "search_grep"}`.
   Shell/test tools keep `cwd`.
7. Truncation: if the body exceeds `limit`, cut at the last `\n` before
   `limit` and append `\n[output truncated at <limit> chars]`. Never cut
   mid-line, except when a single line is longer than `limit`.

**Replace call sites** (keep everything else in those loops unchanged):
- `src/agents/worker.py` ~line 472 (contract error) and ~line 590 (normal
  result + `hint`).
- `src/agents/orchestrator_explore.py` ~lines 323 and 362.
- `src/agents/code_review.py` ~line 227.
- `src/agents/ask.py` ~line 318: use `render_tool_body`, then apply the
  secret masking. Note `redact_text` keeps the **tail** when it truncates, so
  call `redact_text(body, limit=len(body) + 1)` (masking only) after
  `render_tool_body(..., limit=_MAX_ASK_FEEDBACK_CHARS)` has already
  truncated, and wrap it in the fence language returned.

**Event diagnostics:** in `event_diagnostics`, add `"truncated"` and
`"unchanged"` to the copied keys tuple so new logs record them.

**Tests** `tests/agents/test_tool_feedback.py`:
- a 500-line file read renders `L1-...`, contains no `\\n` escapes and no
  `"cwd"`, and a long body is cut on a line boundary with the marker;
- a failure result is compact JSON;
- with the flag off, output equals the old `compact_tool_result` wrapper
  byte for byte (monkeypatch settings);
- `ask` feedback still masks `api_key=sk_abcdefgh123`.

**Done when:** suite green; grep shows no remaining
`compact_tool_result(tool_result)` in the four agent loops.

---

## Task 4 — `read_file` line-aligned character budget

**Change** `read_file` in `src/tools/file_ops.py` (signature unchanged):
- When `text_tool_results` is on: `max_chars = tool_result_max_chars - 300`
  (room for the header/footer). Starting at `offset`, add whole lines until
  `limit` lines are taken or the next line would exceed `max_chars`. Always
  return at least one line; if that single line exceeds `max_chars`, cut it
  and mark truncated.
- Add to the success dict: `"truncated": bool` (true when the file has lines
  after `end_line` that weren't returned because of the char budget **or**
  the limit) and `"next_offset": end_line + 1 if truncated else None`.
- With the flag off: current behaviour plus the two new keys (computed from
  the limit only). Keep all existing keys.
- `_READ_THIS_MILESTONE` behaviour is unchanged.

**Docs:** fix the `read_file` block in `config/skills.md` (the `offset`/`limit`
lines have a stray leading `-`). Document that each call returns at most
~100 lines, and that the result says where to continue (`next_offset`).

**Tests** (add to `tests/test_context_efficiency.py`): a 1,000-line file with
default args returns `truncated=True`, `next_offset == end_line + 1`, and
content under the budget; `offset=next_offset` continues seamlessly; a
10-line file returns `truncated=False`.

---

## Task 5 — Read deduplication ledger

**Goal:** when the model re-reads a range it can still see in its context,
reply "unchanged" instead of re-sending the content. The reviewer and Ask
loops send only `conversation[0]` plus the last 15 messages
(`trim_conversation(..., max_turns=16)`); the worker sends the last
`max_worker_history_turns`. A re-read is only redundant if the earlier result
is still inside that window.

**New file** `src/agents/read_ledger.py`:

```python
class ReadLedger:
    def __init__(self, max_turns: int) -> None: ...
    def observe(self, args: dict, result: dict, conversation_len: int) -> dict:
        """Call right after dispatching read_file. Returns `result`, or an 'unchanged' stub."""
    def commit(self, message_index: int) -> None:
        """Call right after appending the user message that carries this batch's results."""
    def record_visible(self, result: dict, message_index: int) -> None:
        """Register content already placed in the conversation (e.g. prefetch at index 0)."""
```

Semantics:
- Only `read_file` results with `success=True` and no `unchanged` key count.
- Key = `(workspace_relative_path, start_line, end_line)`; value = sha1 of
  `content` plus the message index where it was delivered.
- `observe`: if the key exists, its hash equals the new content's hash, and
  the entry is **visible**, return
  `{"success": True, "unchanged": True, "workspace_relative_path": ..., "start_line": ..., "end_line": ..., "total_lines": ..., "note": "Unchanged: identical to the read_file result for <path> L<a>-<b> shown earlier in this conversation. Content not repeated."}`.
  Otherwise put the entry in a pending list and return `result` unchanged.
- Visibility of an entry with index `i`, checked before this turn's two
  messages are appended: `n = conversation_len + 2`;
  visible if `i == 0` or `n <= max_turns` or `i >= n - (max_turns - 1)`.
  Pending entries from the same batch are always visible.
- `commit(i)` moves the pending entries to index `i` (overwriting older
  entries with the same key).
- File changes are handled by the hash: a different hash means a new read.

**Integrate** in all four loops when `runtime.context.read_file_dedupe` is on.
Create one ledger per call of `run_worker` / `run_code_review` /
`run_orchestration_explore` / the Ask loop, with that loop's `max_turns`:
- immediately after `tool_result = dispatch(tool_name, args)` and before the
  `tool.result` emit: `if tool_name == "read_file": tool_result = ledger.observe(args, tool_result, len(conversation))`;
- immediately after the loop appends the `{"role": "user", ...}` message
  carrying the batch results: `ledger.commit(len(conversation) - 1)`.

Read each loop to find where that append happens. In the worker, it's after
`next_msg` is built (~line 640 onward).

**Tests** `tests/agents/test_read_ledger.py`: hit within the window;
miss after the entry falls out of the window (simulate
`conversation_len` growing); miss when content changes; same-batch
duplicate is a hit; `record_visible(..., 0)` is always visible.

---

## Task 6 — `search_grep` upgrade

**Change** `search_grep` in `src/tools/system_ops.py`:

```python
def search_grep(query: str, target_dir: str = ".", max_results: Optional[int] = None,
                context: int = 0, files_only: bool = False, glob: Optional[str] = None,
                ignore_case: bool = False) -> dict[str, Any]:
```

- `max_results` default = `runtime.context.grep_default_max_results`; clamp
  to 1..500. `context` clamps to 0..3.
- **ripgrep path:** use `rg --json --max-count 50 --max-columns 500`, plus
  `-C <context>` if > 0, `-i` if `ignore_case`, `--glob <glob>` if given,
  then `--`, `query`, and the relative target. The `--` fixes queries that
  start with `-`. Today's code passes `--max-count max_results`, which is a
  **per-file** cap, not a total.
  - Parse JSON lines: `type == "match"` → `data.path.text`,
    `data.line_number`, `data.lines.text` (rstrip `\n`);
    `type == "context"` → same fields, stored separately;
    `type == "summary"` → `data.stats.matches` (total matches) and
    `data.stats.searches_with_match` (total files).
  - Keep the sensitive-path filtering exactly as now.
- **files_only:** `rg --count-matches` (no `--json`) with the same flags;
  each output line is `path:count`. Return `files: [{"file", "count"}]`,
  capped at `max_results`.
- **Python fallback:** same semantics. Also skip directories in
  `_SKIP_TREE_DIRS` (import from `src.tools.file_ops`); today the fallback
  walks `.venv`. Use `re.IGNORECASE`, `fnmatch` on the relative path for
  `glob`, and a `collections.deque` for context lines.
- Return dict (backwards compatible — `matches` stays a list of
  `{"file", "line_no", "text"}`, so `build_workspace_orientation` keeps working):
  `success, matches, match_count, total_matches, total_files, truncated, cwd`,
  plus `context_lines: {file: {line_no(str): text}}` when `context > 0`, and
  `files` when `files_only`.

**Rendering** (update the `search_grep` branch in `tool_feedback.py`):

```
search_grep `<query>`: <total_matches> matches in <total_files> files (showing <match_count>)
src/a.py
  12: <text cut to grep_max_line_chars>
  13- <context line>
src/b.py
  40: ...
```

Use `files_only` → `path (count)` per line.

**Contracts** (`src/tools/tool_contracts.py`): add optional
`context: int, files_only: bool, glob: str, ignore_case: bool`; add aliases
`"case_insensitive": "ignore_case"`, `"include": "glob"`, `"files": "files_only"`.

**Docs:** update the `search_grep` block in `config/skills.md`; the table and
rules in `_EXPLORE_TOOLS_MD`; `_TOOLS_MD` in `code_review.py` (replace the
`read_file app.py` example with a grep-then-read example); and the Ask tool
docs. Add the rule: "Use `files_only` to find where something lives, then
`read_file` with `offset`/`limit`."

**Tests:** extend `tests/test_tool_protocol.py` (or a new
`tests/test_search_grep.py`) for: total vs shown counts; `context=1` returns
context lines; `files_only`; `glob="*.py"`; `ignore_case`; a query starting
with `-`; the fallback (monkeypatch `_run_argv` to return returncode 2)
skipping `.venv`.

---

## Task 7 — Planning → worker handoff (`context_refs`)

**Why:** the orchestrator already finds the right code during exploration,
but only `target_files` reaches the worker, so the worker searches again. The
same happens from review → hotfix: review findings carry `path:line`
evidence that the hotfix worker never sees.

**7a. Plan schema** — `config/orchestrator.md`: add an optional field to the
milestone example:

```json
"context_refs": [
  {"path": "src/api/routes.py", "lines": "40-88", "symbol": "create_user", "why": "endpoint to extend"}
]
```

Rules to add: optional; at most 6; only ranges you actually read or found with
grep during exploration; `lines` is `"start-end"`, span ≤ 120 lines; never
paste code here.

**7b. Sanitizer** — `src/agents/utils.py`:

```python
def sanitize_context_refs(refs: Any, workspace_root: Path) -> list[dict[str, Any]]:
```

- Accept only a list of dicts. Normalize the path with
  `normalize_workspace_path`; drop refs that are outside the workspace,
  sensitive (`is_sensitive_workspace_path`), or not an existing file.
- Parse `lines` as `"a-b"` or `"a"` (a single line → `a-(a+40)`). Clamp to
  `[1, total_lines]`. If `b - a + 1 > 120`, set `b = a + 119`.
- Cut `symbol` to 80 chars and `why` to 160. De-duplicate by
  `(path, a, b)`. Keep at most 6. Output
  `{"path", "start", "end", "symbol", "why"}`.
- Never raise; bad input → `[]`.
- `validate_plan_payload` must **not** reject plans over `context_refs`.

**7c. Review → hotfix** — `src/agents/contracts.py`,
`hotfix_milestone_from_review`: build raw refs from each actionable finding's
`evidence` strings with
`re.compile(r"([\w./-]+\.\w+):(\d+)")`. For each match:
`lines = f"{max(1, n - 15)}-{n + 25}"`, `why = finding.title`. Put them on the
returned milestone as `"context_refs"`. Sanitizing happens in the worker (7d).

**7d. Worker** — `src/agents/worker.py`. When
`runtime.context.context_refs_enabled` is on:
- In `_normalize_milestone_for_worker`, set
  `ms["context_refs"] = sanitize_context_refs(milestone.get("context_refs"), get_workspace_root())`.
- In `_worker_milestone_brief`, after the target-files list, add (only if
  there are refs):
  ```
  ### Code located during planning
  - `src/api/routes.py` L40-88 (create_user): endpoint to extend
  Read these ranges with read_file offset/limit instead of searching for them again.
  ```
- If `context_refs_prefetch` is also on, and this is a fresh conversation
  (not `prior_conversation`): for each ref in order, call
  `dispatch("read_file", {"file_path": p, "offset": a, "limit": b - a + 1})`,
  render each with `render_tool_body`, and stop before the running total
  exceeds `context_refs_prefetch_max_chars`. Append the blocks to the first
  user turn under `### Prefetched code (current contents)`, then call
  `ledger.record_visible(result, 0)` for each one.
- Emit `worker.context_refs` with `count`, `prefetched` and `prefetched_chars`.

**Tests** `tests/agents/test_context_refs.py`: sanitizer cases (missing file,
out-of-range clamp, span cap, sensitive file, garbage input); evidence parsing
in `hotfix_milestone_from_review`; the brief contains the section only when
refs exist; with the flag off, the brief is unchanged.

---

## Task 8 — Code index (Step 2 core)

**New package** `src/code_index/` (add `"src.code_index"` to
`[tool.setuptools] packages` in `pyproject.toml`, and `networkx>=3.0` to
`requirements.txt`).

**8a. Models + Python parser** — `models.py`, `python_parser.py` (stdlib `ast`):
- `Symbol(name, qualname, kind, path, start_line, end_line, signature, parent)`
  where kind ∈ `class|function|method|constant`.
  - Module-level `FunctionDef`/`AsyncFunctionDef` → `function`;
    `ClassDef` → `class`; functions inside a class → `method` with
    `qualname = "Class.method"`; module-level `Assign` to an `UPPER_CASE`
    name → `constant`.
  - Signature: `def name(<ast.unparse(node.args)>) -> <ret>` or
    `class Name(<bases>)`, cut to 160 chars. `end_line = node.end_lineno`.
- `Ref(path, line, name, kind, enclosing)` where kind ∈
  `call|attr|import|inherit`. Calls whose func is a `Name` →
  name; whose func is an `Attribute` → `attr` name; class bases → `inherit`.
  `enclosing` is the qualname of the containing def, or `""`.
- `Import(path, module, names)` from `Import`/`ImportFrom`.
- `parse_python(path_rel, source) -> ParseResult`. On `SyntaxError`, return an
  empty result with `error` set; never raise.

**8b. Optional JS/TS parser** — `ts_parser.py`:
`try: from tree_sitter_language_pack import get_parser except ImportError: get_parser = None`.
Walk node types `function_declaration`, `class_declaration`,
`method_definition`, `lexical_declaration` (const with `arrow_function`
value), `import_statement`, `call_expression`. If the import fails, `.js/.ts`
files are skipped and nothing errors. **This sub-task is optional**: do it
only if `pip install tree-sitter tree-sitter-language-pack` works on Python
3.10. Otherwise leave a stub that returns `None`.

**8c. Store** — `store.py`, SQLite at
`resolve_home() / "code_index" / f"{sha1(str(workspace_root.resolve()))[:12]}.db"`
(`resolve_home` is in `src/settings/store.py`). The index must never be
written inside the user's workspace.

```sql
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT);
CREATE TABLE IF NOT EXISTS files (path TEXT PRIMARY KEY, sha1 TEXT, mtime REAL, size INT,
                                  lang TEXT, total_lines INT, error TEXT);
CREATE TABLE IF NOT EXISTS symbols (id INTEGER PRIMARY KEY, path TEXT, name TEXT, qualname TEXT,
                                    kind TEXT, start_line INT, end_line INT, signature TEXT, parent TEXT);
CREATE TABLE IF NOT EXISTS refs (path TEXT, line INT, name TEXT, kind TEXT, enclosing TEXT);
CREATE TABLE IF NOT EXISTS imports (path TEXT, module TEXT, names TEXT);
CREATE INDEX IF NOT EXISTS idx_sym_name ON symbols(name);
CREATE INDEX IF NOT EXISTS idx_sym_path ON symbols(path);
CREATE INDEX IF NOT EXISTS idx_ref_name ON refs(name);
CREATE INDEX IF NOT EXISTS idx_ref_path ON refs(path);
```

Store `schema_version=1` and an integer `version` in `meta`; bump `version`
on every change (repo-map caching uses it). Open a new connection per public
call (API threads), with `PRAGMA journal_mode=WAL`.

**8d. Sync** — `sync.py`:
- `list_source_files(root) -> list[str]`: if `(root / ".git")` exists, run
  `git ls-files -co --exclude-standard` (subprocess, `cwd=root`,
  `timeout=10`). Otherwise use `os.walk`, pruning `_SKIP_TREE_DIRS` from
  `src.tools.file_ops`. Then filter by supported suffixes (`.py`, plus
  `.js/.jsx/.ts/.tsx` if 8b is available), drop files over 1 MB, and drop
  sensitive paths.
- `ensure_index(root) -> dict` (stats: files, parsed, removed, ms): re-parse
  a file only when `(mtime, size)` changed **and** its sha1 changed. Delete
  rows for files that disappeared.
- `reindex_file(root, rel_path) -> None`.
- `index_available(root) -> bool`: `code_index_enabled` and
  `len(list_source_files(root)) >= code_index_min_source_files`. Cache the
  file count per root for 60 s.
- **Hook:** in `src/tools/__init__.py` `dispatch`, after a successful
  `write_file`/`patch_file`, call `reindex_file` inside `try/except Exception: pass`.
  Only do this if the index db already exists; a write must never trigger a
  full index build.

**Tests** `tests/code_index/test_python_parser.py`,
`tests/code_index/test_sync.py` (use `tmp_path` plus a monkeypatched
`resolve_home`): definitions/methods/constants/signatures/end lines; calls and
imports; syntax error tolerated; incremental sync re-parses only the changed
file; a deleted file is removed; `reindex_file` updates symbols.

---

## Task 9 — Code navigation tools

**New file** `src/tools/code_nav.py`. Each function calls
`ensure_index(get_workspace_root())` first (cheap when warm). When
`index_available` is false, return
`{"success": False, "error": "Code index unavailable for this workspace; use search_grep/read_file."}`.

| Function | Args | Returns |
|---|---|---|
| `file_outline` | `file_path: str` | `symbols: [{kind, qualname, signature, start_line, end_line}]` (≤150), `total_lines`. An unsupported suffix → error `"No outline for <suffix> files; use read_file."` |
| `find_symbol` | `name: str, kind: str = None` | ≤20 matches where `name == name`, `qualname == name`, or `qualname` ends with `"." + name`; each has `path` plus the outline fields |
| `find_references` | `name: str, max_results: int = 30` | `refs: [{path, line, kind, enclosing, text}]` with `text` read from the file (cut to 160 chars), `total`. Order: refs in files that import the defining module first (module from the path: `src/agents/worker.py` → `src.agents.worker`; match `imports.module` exactly or as a suffix), then the rest. Exclude the definition lines themselves. |
| `read_symbol` | `name: str, file_path: str = None` | Resolve to exactly one definition (if there are several and no `file_path` → `success False`, `error "ambiguous"`, `candidates` list). Then return `read_file(path, offset=start_line, limit=end_line - start_line + 1)` plus `"symbol": qualname`, so the char budget, `next_offset` and the ledger all apply. |

**Wire-up:**
- `src/tools/__init__.py` `_TOOLS`: add the four tools.
- `tool_contracts.py`: schemas plus aliases (`path`/`file` → `file_path`;
  `symbol`/`query` → `name`).
- `tool_feedback.py` text renderers, lang `text`:
  - outline: `<path> (<n> symbols, <total_lines> lines)` then
    `  L12-40 def foo(a, b)`, indented two more spaces per nesting level;
  - find_symbol: `<path> L12-40 <signature>` per line;
  - find_references: `<total> references to <name> (showing n)` then
    `<path>:<line> [<enclosing>] <text>`;
  - read_symbol: same as `read_file`, with a header suffix ` (<qualname>)`.
  - Also make the ledger (Task 5) treat `read_symbol` results like `read_file`.
- `config/skills.md`: four new skill blocks in the existing format (with
  `**Keywords:**`).
- Availability: in `src/main.py`, at the place where `_CORE_WORKER_TOOLS` are
  added to `active_tools` (~line 2341), add the four tools and their skill
  docs **only if** `index_available(workspace_root)`. In
  `orchestrator_explore.py`, `code_review.py` and `ask.py`, add a helper
  `code_nav_tools_md(root) -> str` (put it in `src/tools/code_nav.py`) that
  returns the table rows, or `""` when unavailable. Append it to each loop's
  tools doc, and extend that loop's allowed tool set only when available.
  Small and new projects must see **no** new prompt text.
- Add a doc rule in each: "For large files, use `file_outline` then
  `read_symbol` instead of reading the whole file."

**Tests** `tests/test_code_nav.py`: build a small fake repo (≥ 3 files, with
`code_index_min_source_files` monkeypatched to 1); check each tool's output,
the reference ordering, the ambiguity error, and the unavailable message when
the index is disabled.

---

## Task 10 — Repo map and prompt integration

**New file** `src/code_index/repo_map.py`:

```python
def build_repo_map(root: Path, *, focus_files: list[str], focus_names: list[str], budget_tokens: int) -> str:
```

- Graph: `networkx.DiGraph` with one node per indexed file. For each ref
  `(A, name)`: `defs = {files defining name}`. Skip `name` if it is in
  `dir(builtins)`, `len(name) < 3`, `len(defs) > 5`, or it starts with `_`
  (unless it is defined in a focus file). For each `B in defs` with `B != A`,
  add `1 / len(defs)` to `count[A, B]`. Edge weight = `sqrt(count)`.
- Personalization: focus files 10, files defining a `focus_names` symbol 5,
  everyone else 1. Run
  `networkx.pagerank(G, alpha=0.85, personalization=p, weight="weight")`. If
  the graph has no edges, rank by symbol count.
- Render: focus files first, then by rank. For each file, list up to 12
  symbols (top-level plus methods), preferring symbols referenced from other
  files. Format:
  ```
  src/agents/worker.py
    L104 def run_worker(milestone, plan, curated_tools_md, ...)
    L884 def _workspace_context_block(target_files=None)
  ```
  Estimate tokens as `len(text) // 4`. Stop before going over
  `budget_tokens`, and always finish a file's line block cleanly.
- Cache with `functools.lru_cache(maxsize=32)` on an inner function keyed by
  `(str(root), meta.version, tuple(sorted(focus_files)), tuple(sorted(focus_names)), budget_tokens)`.

**Tool** `repo_map(focus_files: list = None, budget_tokens: int = 1000)`:
clamp the budget to 200..2000. Register it like the Task 9 tools, with the
same availability rule.

**Integration** (only when `index_available(root)`; otherwise unchanged):
- `build_workspace_orientation` (`orchestrator_explore.py`; the reviewer uses
  it too): run the grep preflight **first** (no change to its output), then
  build the sections in the same order as now, except the directory tree uses
  `max_depth=2` capped at 1,500 chars, and a new `### Repo map (ranked)`
  section follows it. Use `repo_map_tokens_orchestrator`. Focus files are
  grep-hit files, previous plan `target_files`, and paths in the request
  (`_FILE_PATH_RE`). Focus names are the non-path grep patterns.
- `_workspace_context_block` (`worker.py`): tree at `max_depth=2` plus a
  repo map focused on `target_files` and `context_refs` paths, using
  `repo_map_tokens_worker`.
- Emit nothing new from these helpers (no emitter there). Instead, print one
  line in the existing style:
  `print(f"  [CodeIndex] repo map {chars} chars, {files} files, {ms:.0f} ms")`.

**Tests** `tests/code_index/test_repo_map.py`: focus files appear first; the
budget is respected; a file referenced by many others ranks above an
isolated one; an empty graph doesn't crash; orientation is unchanged when the
index is unavailable.

---

## Task 11 — Final checks

1. `.venv/bin/python -m pytest -q`: everything green except the pre-existing
   browser test.
2. `.venv/bin/python -m flake8 --max-line-length 120` on every new or changed
   file (fix only your own lines).
3. Cold-index this repo once and report the time and file count:
   `.venv/bin/python -c "from pathlib import Path; from src.code_index.sync import ensure_index; print(ensure_index(Path('.')))"`.
4. Report a list of what was implemented, what was skipped (e.g. 8b), and any
   deviation from this plan with the reason.

---

## For the human: running the comparison

1. `python scripts/compare_sessions.py list` and pick the baseline run ids
   (`<session>#<n>`) for the tasks you will repeat.
2. Re-run the same requests with the **same** model, provider, and
   `settings.json` values (especially `max_review_tool_calls`,
   `max_worker_tool_calls`, and role temperatures) as the baseline. The
   models sample with temperature > 0, so run each task twice if you can.
3. Ablations, each a separate set of runs:
   - **A — Step 1 only:** `runtime.context.code_index_enabled=false`,
     `context_refs_prefetch=false`.
   - **B — Step 1 + 2:** defaults.
   - **C — B + prefetch:** `context_refs_prefetch=true`.
4. Fill `pairs.csv` (`task,baseline,candidate`) and run
   `python scripts/compare_sessions.py compare --pairs pairs.csv`.

**Keep a configuration only if**, averaged over tasks: prompt tokens ≤
baseline, mission status and milestones passed are not worse, and wall-clock
(`total_elapsed_ms`) is not worse by more than 10%. Judge C against B, not
against the baseline.

**What to expect:** the biggest change should be in the reviewer and hotfix
roles (most of your current prompt tokens), from fewer whole-file reads and
fewer repeated reads. One side effect to watch for: because truncated reads
now say where to continue, a model that previously gave up on a long file may
now page through it. That shows up as more `read_file` calls but should
improve findings; check whether `file_outline`/`read_symbol` usage offsets it
in run B.
