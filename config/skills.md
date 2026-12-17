<!-- SKILL_START: read_file -->
## Skill Name: read_file
- **Description:** Reads the raw string content of an individual file in the workspace. Always call this before writing or patching a file to understand its current state.
- **Keywords:** read, file, content, inspect
- **Parameters:**
  - `file_path` (string): Workspace-relative path of the file to read (e.g. `src/utils.py`).
  - `offset` (integer, optional): One-based line number to start from.
  - `limit` (integer, optional): Maximum number of lines to return.
  - `fresh` (boolean, optional): Set to true to resend visible lines. By default, only missing lines are returned with pointers to visible ranges.
- **Returns:** Header `path L<start>-<end> of <total>`, then the lines. Each call returns at most about 100 lines. If the file continues, the last line says `[truncated - continue with read_file offset=N]`; call again with that `offset`. Or an error message if the file does not exist.
- **When to use:** Before any write or patch operation; when validating that a file was correctly written; when debugging unexpected behaviour.
- **Example:**
  ```json
  {"tool": "read_file", "args": {"file_path": "src/utils.py"}, "reasoning": "Need to check existing imports before adding one."}
  ```
<!-- SKILL_END -->

<!-- SKILL_START: serve_app -->
## Skill Name: serve_app
- **Description:** Starts and manages a local development server inside the session jail.
- **Keywords:** serve, start, streamlit, vite, react, fastapi, uvicorn, localhost, app
- **Parameters:**
  - `action` (string): `start`, `list`, `status`, `logs`, or `stop`.
  - `kind` (string, optional): `vite`, `streamlit`, `fastapi`, or `generic`.
  - `port` (integer, optional): Session port in the harness allowlist (9000–9049).
  - `app_path` (string, optional): Streamlit entry point.
  - `module` (string, optional): ASGI module, such as `app:app`.
  - `command` (array, optional): Allowlisted argv for a generic server.
  - `server_id` (string, optional): Existing server identifier for status/logs/stop.
- **Returns:** Managed server identifier, readiness, bounded logs, lifecycle status,
  and (for `list` / errors) the active server registry plus `allowed_ports`.
- **When to use:** Before inspecting a React/Vite, Streamlit, FastAPI, or other local UI.
  Call `list` when the harness reports too many active servers, then `stop` stale ones.
- **Example:**
  ```json
  {"tool": "serve_app", "args": {"action": "start", "kind": "streamlit", "app_path": "app.py", "port": 9000}, "reasoning": "Start the app for local UI checks."}
  ```
  ```json
  {"tool": "serve_app", "args": {"action": "list"}, "reasoning": "See which harness-managed servers are still running."}
  ```
<!-- SKILL_END -->

<!-- SKILL_START: inspect_ui -->
## Skill Name: inspect_ui
- **Description:** Checks a running managed local UI using loopback-only requests
  and the harness-wide Playwright browser backend.
- **Keywords:** inspect, ui, browser, frontend, streamlit, react, visible, assert
- **Parameters:**
  - `server_id` (string): Identifier returned by `serve_app`.
  - `action` (string, optional): `navigate`, `snapshot`, `assert_text`, `flow`,
    `screenshot`, `accessibility`, `audit`, `click`, or `fill`.
  - `path` (string, optional): Local URL path.
  - `text` (string, optional): Text that must be visible for `assert_text`.
  - `selector` (string, optional): Browser locator for `click` or `fill`.
  - `value` (string, optional): Value for `fill`.
  - `steps` (array, optional): Ordered steps for `flow` — each step is an object
    with `action` (`fill`, `click`, `assert_text`, `assert_visible`, `snapshot`,
    `wait`), plus `selector`, `value`, `text`, or `ms` as needed.
- **Returns:** HTTP status, title, bounded visible text, assertion result,
  browser console/page errors, failed requests, accessibility issues, flow step
  results, actionable hints, and sandbox artifact paths when applicable.
- **When to use:** Optional worker preflight after `serve_app`. Use `flow` for
  multi-step interactions in **one** browser session. The validator runs official
  smoke checks after you signal `complete`.
- **Example:**
  ```json
  {"tool": "inspect_ui", "args": {"server_id": "server-1234", "action": "accessibility"}, "reasoning": "Quick a11y preflight before complete."}
  ```
  ```json
  {"tool": "inspect_ui", "args": {"server_id": "server-1234", "action": "flow", "steps": [{"action": "fill", "selector": "#name", "value": "Exercise"}, {"action": "click", "selector": "#add-btn"}, {"action": "assert_text", "text": "Exercise"}]}, "reasoning": "Verify add-habit interaction in one browser session."}
  ```
<!-- SKILL_END -->

<!-- SKILL_START: project_info -->
## Skill Name: project_info
- **Description:** Reports detected project ecosystems, manifests, toolchains, workspace entries, and active sandbox capabilities.
- **Keywords:** project, ecosystem, manifest, package, toolchain, workspace, environment
- **Parameters:**
  - `max_entries` (integer, optional): Maximum bounded workspace entries to return.
- **Returns:** Structured project metadata and a bounded file list.
- **When to use:** At the start of a task or when deciding which test/build capability is appropriate.
- **Example:**
  ```json
  {"tool": "project_info", "args": {}, "reasoning": "Detect the project stack before choosing checks."}
  ```
<!-- SKILL_END -->

<!-- SKILL_START: run_checks -->
## Skill Name: run_checks
- **Description:** Runs bounded test, lint, typecheck, or build checks using the detected project ecosystem.
- **Keywords:** test, build, lint, typecheck, pytest, npm, vitest, go, cargo, maven, gradle
- **Parameters:**
  - `ecosystem` (string, optional): `auto`, `python`, `node`, `go`, `rust`, `jvm`, or `generic`.
  - `checks` (array, optional): Any of `test`, `lint`, `typecheck`, or `build`.
  - `target` (string, optional): Workspace-relative target, default `.`.
  - `args` (array, optional): Additional argv tokens.
  - `timeout` (integer, optional): Maximum duration in seconds.
- **Returns:** Structured result for each check, including argv, return code, output, and policy status.
- **When to use:** After edits, before completion, and whenever the project is not Python-only.
- **Example:**
  ```json
  {"tool": "run_checks", "args": {"ecosystem": "auto", "checks": ["test", "build"]}, "reasoning": "Verify behavior and compilation."}
  ```
<!-- SKILL_END -->

<!-- SKILL_START: write_file -->
## Skill Name: write_file
- **Description:** Creates a completely new file or replaces the entire content of an existing file. Use only for new files or complete rewrites — prefer `patch_file` for targeted edits. Full rewrites of existing files larger than ~60 lines are rejected unless the file was read first this milestone or `rewrite` is true.
- **Keywords:** write, create, file, new
- **Parameters:**
  - `file_path` (string): Workspace-relative destination path. Must be one of the milestone's target files — other paths are rejected.
  - `content` (string): Full file content to write.
  - `rewrite` (boolean, optional): Set true to force a full rewrite of a large existing file without a prior read. Escape hatch — prefer read_file + patch_file.
- **Returns:** Confirmation message with the written byte count.
- **When to use:** Creating new Python modules, config files, or test files from scratch.
- **Example:**
  ```json
  {"tool": "write_file", "args": {"file_path": "src/math_ops.py", "content": "def add(a, b):\n    return a + b\n"}, "reasoning": "Creating the new math_ops module."}
  ```
<!-- SKILL_END -->

<!-- SKILL_START: patch_file -->
## Skill Name: patch_file
- **Description:** Performs a precise search-and-replace inside an existing file without touching surrounding code. Safer than write_file for incremental changes.
- **Keywords:** patch, edit, replace, modify
- **Parameters:**
  - `file_path` (string): Workspace-relative path to the file. Must be one of the milestone's target files — other paths are rejected.
  - `search_string` (string): Exact text to find (must be unique in the file).
  - `replace_string` (string): Text to substitute in place of `search_string`.
- **Returns:** Success confirmation or error if `search_string` was not found.
- **When to use:** Adding an import, fixing a single function, correcting a syntax error without rewriting the whole file.
- **Example:**
  ```json
  {"tool": "patch_file", "args": {"file_path": "src/app.py", "search_string": "import os", "replace_string": "import os\nimport sys"}, "reasoning": "Adding missing sys import."}
  ```
<!-- SKILL_END -->

<!-- SKILL_START: list_directory -->
## Skill Name: list_directory
- **Description:** Recursively maps out and lists all files and subdirectories inside a given project path. Returns an indented tree representation.
- **Keywords:** list, directory, tree, structure
- **Parameters:**
  - `target_dir` (string): Directory path to inspect (e.g. `.` or `src/`).
- **Returns:** Indented directory tree as a string.
- **When to use:** Orienting yourself at the start of a milestone; verifying that a newly created file appears in the correct location.
- **Example:**
  ```json
  {"tool": "list_directory", "args": {"target_dir": "."}, "reasoning": "Understanding current project layout before writing new files."}
  ```
<!-- SKILL_END -->

<!-- SKILL_START: search_grep -->
## Skill Name: search_grep
- **Description:** Performs a regex-based keyword search across the workspace and returns matching lines grouped by file, with line numbers. Output is capped; the summary line gives the true totals.
- **Keywords:** search, grep, regex, find
- **Parameters:**
  - `query` (string): Regex pattern to search for.
  - `target_dir` (string, optional): Restrict search to this directory (default: `.`).
  - `files_only` (boolean, optional): Return only matching file names with match counts. Use this first to find where something lives.
  - `context` (integer, optional): Lines of context around each match, 0-3.
  - `glob` (string, optional): Only search files whose name matches, e.g. `*.py`.
  - `ignore_case` (boolean, optional): Case-insensitive matching.
  - `max_results` (integer, optional): Cap on returned matches.
- **Returns:** `search_grep ...: N matching lines in M files (showing K)`, then each file followed by `line: text` rows.
- **When to use:** Finding where a function or class is defined; locating all usages of a variable; checking if an import already exists. After `files_only` finds a file, use `read_file` with `offset`/`limit` on it.
- **Example:**
  ```json
  {"tool": "search_grep", "args": {"query": "def validate_input", "target_dir": "src", "files_only": true}, "reasoning": "Checking which files already define validate_input."}
  ```
<!-- SKILL_END -->

<!-- SKILL_START: file_outline -->
## Skill Name: file_outline
- **Description:** Lists the classes and functions in one Python file with signatures and line ranges, without reading the file body. Available only when the code index is in use for this workspace.
- **Keywords:** outline, structure, symbols, classes, functions, map, overview
- **Parameters:**
  - `file_path` (string): Workspace-relative path to a `.py` file.
- **Returns:** `<path> (N symbols, M lines)`, then one row per symbol: `L<start>-<end> <signature>`. Methods are indented under their class.
- **When to use:** Before reading a large Python file. Pick the symbol you need, then call `read_symbol` for its body instead of reading the whole file.
- **Example:**
  ```json
  {"tool": "file_outline", "args": {"file_path": "src/agents/worker.py"}, "reasoning": "Finding the worker entry point before reading it."}
  ```
<!-- SKILL_END -->

<!-- SKILL_START: find_symbol -->
## Skill Name: find_symbol
- **Description:** Finds where a class or function is defined in the workspace. Matches the bare name or a qualified name such as `Class.method`. Available only when the code index is in use.
- **Keywords:** definition, symbol, where defined, def, class, locate
- **Parameters:**
  - `name` (string): Symbol name to look up.
  - `kind` (string, optional): `function`, `method`, or `class`.
- **Returns:** `find_symbol `name`: N definition(s)`, then `path L<start>-<end> <signature>` rows.
- **When to use:** Locating a definition when you know its name but not its file. Prefer this over `search_grep` for "where is X defined".
- **Example:**
  ```json
  {"tool": "find_symbol", "args": {"name": "dispatch", "kind": "function"}, "reasoning": "Locating the tool dispatcher."}
  ```
<!-- SKILL_END -->

<!-- SKILL_START: find_references -->
## Skill Name: find_references
- **Description:** Lists call and import sites of a name across Python files. Files that import the defining module are listed first. Available only when the code index is in use.
- **Keywords:** references, usages, callers, who calls, imports, uses
- **Parameters:**
  - `name` (string): Name to find references to.
  - `max_results` (integer, optional): Cap on returned references (default 30, max 100).
- **Returns:** `N references to `name` (showing K)`, then `path:line [enclosing] text` rows.
- **When to use:** Checking who depends on a function before changing its signature. Matching is by name, so common names can return noisy hits; confirm with `read_file` when it matters.
- **Example:**
  ```json
  {"tool": "find_references", "args": {"name": "read_file", "max_results": 15}, "reasoning": "Checking callers before changing read_file."}
  ```
<!-- SKILL_END -->

<!-- SKILL_START: read_symbol -->
## Skill Name: read_symbol
- **Description:** Reads the body of one class or function by name. Returns the same format as `read_file`, so line budgets and `next_offset` paging apply. Available only when the code index is in use.
- **Keywords:** read, body, function, class, source, implementation, method
- **Parameters:**
  - `name` (string): Symbol name, or qualified name such as `Class.method`.
  - `file_path` (string, optional): Restrict to this file. Required when the name is defined in more than one file.
  - `fresh` (boolean, optional): Set to true to resend visible lines. By default, only missing lines are returned with pointers to visible ranges.
- **Returns:** Same as `read_file`, with the symbol name in the header. If the name is ambiguous, returns `error: ambiguous` with `candidates`.
- **When to use:** Reading one function instead of a whole large file. Use `file_outline` or `find_symbol` first if you are unsure of the location.
- **Example:**
  ```json
  {"tool": "read_symbol", "args": {"name": "Orchestrator.plan", "file_path": "src/agents/orchestrator.py"}, "reasoning": "Reading the plan method only."}
  ```
<!-- SKILL_END -->

<!-- SKILL_START: repo_map -->
## Skill Name: repo_map
- **Description:** Shows a ranked map of the workspace: the files that matter most and their main classes and functions with line numbers. Files the request touches rank first, then files the rest of the codebase depends on. Available only when the code index is in use.
- **Keywords:** map, overview, architecture, ranked, structure, important files, dependencies
- **Parameters:**
  - `focus_files` (list of strings, optional): Workspace-relative files to rank first.
  - `budget_tokens` (integer, optional): Approximate size of the map (200-2000, default 1000).
- **Returns:** `repo map: N files`, then file paths followed by indented `L<line> <signature>` rows.
- **When to use:** Orienting in an unfamiliar part of the codebase before searching. Use the map to pick files, then `file_outline` or `read_symbol`.
- **Example:**
  ```json
  {"tool": "repo_map", "args": {"focus_files": ["src/agents/worker.py"], "budget_tokens": 800}, "reasoning": "Seeing what the worker depends on before editing it."}
  ```
<!-- SKILL_END -->

<!-- SKILL_START: run_pytest -->
## Skill Name: run_pytest
- **Description:** Runs the Python test suite (pytest) on a targeted test file or directory. Captures stdout, stderr, and exit code.
- **Keywords:** test, pytest, assert, validation
- **Parameters:**
  - `test_path` (string): Path to a test file or directory (e.g. `/tests/test_math.py`).
  - `extra_args` (string, optional): Additional pytest flags (e.g. `-v --tb=short`).
- **Returns:** Dict with `stdout`, `stderr`, `returncode`, and `passed` (bool).
- **When to use:** Verifying that an implementation passes its test contract; debugging failing tests after a code change.
- **Example:**
  ```json
  {"tool": "run_pytest", "args": {"test_path": "tests/test_math.py", "extra_args": "-v"}, "reasoning": "Running milestone validation tests."}
  ```
<!-- SKILL_END -->

<!-- SKILL_START: run_linter -->
## Skill Name: run_linter
- **Description:** Executes flake8 or black --check on a target file or directory to detect syntax and style issues.
- **Keywords:** lint, flake8, style, quality
- **Parameters:**
  - `target_path` (string): File or directory to lint.
  - `tool` (string, optional): `"flake8"` (default) or `"black"`.
  - `extra_args` (string, optional): Additional linter flags (e.g. `--max-line-length=120`).
- **Returns:** Dict with `stdout`, `stderr`, `returncode`, and `clean` (bool — True if no issues).
- **When to use:** Before finalising any Python file; as part of the validation contract execution.
- **Example:**
  ```json
  {"tool": "run_linter", "args": {"target_path": "/src/utils.py", "tool": "flake8", "extra_args": "--max-line-length=120"}, "reasoning": "Checking PEP8 compliance before signalling completion."}
  ```
<!-- SKILL_END -->

<!-- SKILL_START: git_commit -->
## Skill Name: git_commit
- **Description:** Stages all modified workspace files and creates a git commit with the supplied message. Called automatically by the runtime upon a PASS verdict — workers should not call this directly.
- **Keywords:** commit, save, checkpoint, git
- **Parameters:**
  - `message` (string): Conventional-commit-style message (e.g. `feat(M2): implement input validation`).
- **Returns:** Confirmation with the new commit hash.
- **When to use:** Only called by the runtime pipeline after a validator PASS; never call manually during implementation.
- **Example:**
  ```json
  {"tool": "git_commit", "args": {"message": "feat(M1): scaffold project structure"}, "reasoning": "Saving validated milestone as a permanent checkpoint."}
  ```
<!-- SKILL_END -->

<!-- SKILL_START: git_diff -->
## Skill Name: git_diff
- **Description:** Shows the pending diff between the workspace and the last committed HEAD, helping both the worker and validator understand what changed.
- **Keywords:** diff, changes, git, review
- **Parameters:** None
- **Returns:** Unified diff string of all uncommitted changes.
- **When to use:** Before signalling completion to verify that only intended changes were made; during adversarial validation to inspect exact edits.
- **Example:**
  ```json
  {"tool": "git_diff", "args": {}, "reasoning": "Reviewing all changes before completion signal."}
  ```
<!-- SKILL_END -->

<!-- SKILL_START: install_dependency -->
## Skill Name: install_dependency
- **Description:** Installs a Python package via pip (idempotent — already-installed packages succeed immediately). Managed sessions install into the session venv and the package is appended to `requirements.txt` if it exists. Attached external projects install into the project's own venv (`.venv`/`venv`, created if missing); a project's `requirements.txt` is never modified. **Required before complete** when target files import third-party libraries.
- **Keywords:** install, pip, package, dependency, pygame, flask, httpx, requirements, third-party, runtime
- **Parameters:**
  - `package_name` (string): Package identifier, optionally with version pin (e.g. `httpx>=0.27.0`, `pygame`).
- **Returns:** pip install stdout/stderr and success flag.
- **When to use:** Before signalling `complete` whenever you add a non-stdlib third-party import (e.g. `import pygame`) in a target file. The session venv only includes pytest, flake8, and black by default.
- **Example:**
  ```json
  {"tool": "install_dependency", "args": {"package_name": "pygame"}, "reasoning": "main.py imports pygame; install before complete."}
  ```
  ```json
  {"tool": "install_dependency", "args": {"package_name": "httpx>=0.27.0"}, "reasoning": "Need httpx for async HTTP client in the new module."}
  ```
<!-- SKILL_END -->

<!-- SKILL_START: uninstall_dependency -->
## Skill Name: uninstall_dependency
- **Description:** Uninstalls a Python package via pip and removes it from `requirements.txt` if present. Cleans both the Python environment and the dependency list, fully removing all matching lines by base name (e.g., "httpx" will remove "httpx==...", "httpx>=...", etc.).
- **Keywords:** uninstall, pip, package, dependency, remove, requirements.txt
- **Parameters:**
  - `package_name` (string): Package name with optional version specifier (e.g. `"httpx>=0.27.0"`).
- **Returns:** Dict containing `success` (bool), `stdout` (string), and `stderr` (string), indicating removal status and output.
- **When to use:** When a package should be removed from both the runtime and the workspace's requirements manifest.
- **Example:**
  ```json
  {"tool": "uninstall_dependency", "args": {"package_name": "httpx"}, "reasoning": "The httpx package is now unused and should be fully removed from the environment and requirements.txt."}
  ```
<!-- SKILL_END -->

<!-- SKILL_START: run_shellscript -->
## Skill Name: run_shellscript
- **Description:** Executes an arbitrary shell script or command inside the workspace directory with a configurable timeout. Do not run `cd workspace`; tool calls already start at the workspace root. Useful for build steps, data generation, or environment checks that don't map to a dedicated tool.
- **Keywords:** shell, bash, script, execute
- **Parameters:**
  - `script` (string): The shell command or multi-line bash script to run.
  - `timeout` (integer, optional): Maximum execution time in seconds (default: 30).
- **Returns:** Dict with `stdout`, `stderr`, `returncode`, and `timed_out` (bool).
- **When to use:** Running build scripts, initialising a database schema, generating fixtures, or any bespoke validation step not covered by run_pytest or run_linter.
- **Example:**
  ```json
  {
  "tool": "run_shellscript", "args": {"script": "python -c 'import app; print(app.VERSION)'", "timeout": 10},"reasoning": "Check that the local app module imports successfully."}
  ```
<!-- SKILL_END -->
