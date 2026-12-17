"""Ranked, budgeted map of the workspace: files and their main symbols.

Graph: one node per indexed file; an edge A -> B when A references a name that
B defines (weight = sqrt of the summed fractional counts). PageRank is
personalised toward focus files so the map shows what the current request
touches first, then what the rest of the codebase depends on.
"""

from __future__ import annotations

import builtins
import math
import time
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Iterable, Optional

import networkx as nx

from src.code_index.store import IndexStore
from src.code_index.sync import ensure_index, index_available, index_db_path

_BUILTIN_NAMES = frozenset(dir(builtins))
_MIN_NAME_LEN = 3
_MAX_DEFS_PER_NAME = 5
_SYMBOLS_PER_FILE = 12
_CHARS_PER_TOKEN = 4
_FOCUS_WEIGHT = 10.0
_NAME_MATCH_WEIGHT = 5.0
_BASE_WEIGHT = 1.0


@dataclass(frozen=True)
class RepoMapResult:
    text: str
    files: int
    elapsed_ms: float


def _rank(graph: nx.DiGraph, personalization: dict[str, float], symbol_counts: dict[str, int]) -> dict[str, float]:
    if graph.number_of_edges() == 0:
        total = float(sum(symbol_counts.values())) or 1.0
        return {node: symbol_counts.get(node, 0) / total for node in graph.nodes}
    try:
        return nx.pagerank(graph, alpha=0.85, personalization=personalization, weight="weight")
    except nx.PowerIterationFailedConvergence:
        total = float(sum(symbol_counts.values())) or 1.0
        return {node: symbol_counts.get(node, 0) / total for node in graph.nodes}


def _render(
    store: IndexStore,
    focus_files: tuple[str, ...],
    focus_names: tuple[str, ...],
    budget_tokens: int,
) -> tuple[str, int]:
    files = store.list_files()
    symbols_by_file: dict[str, list] = {path: [] for path in files}
    defs_by_name: dict[str, set[str]] = {}
    for path, sym in store.all_symbols():
        if path not in symbols_by_file:
            continue
        symbols_by_file[path].append(sym)
        defs_by_name.setdefault(sym.name, set()).add(path)

    focus = {path for path in focus_files if path in files}
    named_files = {path for name in focus_names for path in defs_by_name.get(name, ())}

    referenced_elsewhere: set[tuple[str, str]] = set()
    counts: dict[tuple[str, str], float] = {}
    for path, ref in store.all_refs():
        if path not in files:
            continue
        name = ref.name
        defs = defs_by_name.get(name)
        if not defs:
            continue
        if name in _BUILTIN_NAMES or len(name) < _MIN_NAME_LEN:
            continue
        if name.startswith("_") and not (defs & focus):
            continue
        if len(defs) > _MAX_DEFS_PER_NAME:
            continue
        for target in defs:
            if target == path:
                continue
            referenced_elsewhere.add((target, name))
            counts[(path, target)] = counts.get((path, target), 0.0) + 1.0 / len(defs)

    graph = nx.DiGraph()
    graph.add_nodes_from(files)
    for (source, target), value in counts.items():
        graph.add_edge(source, target, weight=math.sqrt(value))

    personalization = {
        node: (_FOCUS_WEIGHT if node in focus else _NAME_MATCH_WEIGHT if node in named_files else _BASE_WEIGHT)
        for node in graph.nodes
    }
    symbol_counts = {path: len(syms) for path, syms in symbols_by_file.items()}
    ranks = _rank(graph, personalization, symbol_counts)

    ordered = sorted(
        graph.nodes,
        key=lambda node: (node not in focus, -ranks.get(node, 0.0), node),
    )

    budget_chars = max(0, budget_tokens) * _CHARS_PER_TOKEN
    lines_out: list[str] = []
    used = 0
    shown = 0
    for path in ordered:
        # Constants only earn a line when another file uses them.
        candidates = [
            sym for sym in symbols_by_file.get(path, [])
            if sym.kind != "constant" or (path, sym.name) in referenced_elsewhere
        ]
        candidates.sort(key=lambda sym: ((path, sym.name) not in referenced_elsewhere, sym.start_line))
        chosen = sorted(candidates[:_SYMBOLS_PER_FILE], key=lambda sym: sym.start_line)

        block = [path]
        block_chars = len(path) + 1
        for sym in chosen:
            line = f"  L{sym.start_line} {sym.signature}"
            if used + block_chars + len(line) + 1 > budget_chars:
                break
            block.append(line)
            block_chars += len(line) + 1
        if used + block_chars > budget_chars:
            break  # the header alone does not fit: stop cleanly
        if chosen and len(block) == 1:
            break  # symbols exist but none fit: stop before a bare header
        lines_out.extend(block)
        used += block_chars
        shown += 1
    return "\n".join(lines_out), shown


@lru_cache(maxsize=32)
def _cached(
    root: str,
    version: int,
    focus_files: tuple[str, ...],
    focus_names: tuple[str, ...],
    budget: int,
) -> tuple[str, int]:
    store = IndexStore(index_db_path(Path(root)))
    return _render(store, focus_files, focus_names, budget)


def build_repo_map(
    root: Path,
    *,
    focus_files: Iterable[str],
    focus_names: Iterable[str],
    budget_tokens: int,
) -> str:
    """Rendered map text for an already-built index (no sync)."""
    text, _ = _cached_for(root, focus_files, focus_names, budget_tokens)
    return text


def _cached_for(
    root: Path,
    focus_files: Iterable[str],
    focus_names: Iterable[str],
    budget_tokens: int,
) -> tuple[str, int]:
    root = root.resolve()
    store = IndexStore(index_db_path(root))
    files_key = tuple(sorted(set(focus_files)))
    names_key = tuple(sorted(set(focus_names)))
    return _cached(str(root), store.version(), files_key, names_key, int(budget_tokens))


def repo_map_for_workspace(
    root: Path,
    *,
    focus_files: Iterable[str],
    focus_names: Iterable[str],
    budget_tokens: int,
) -> Optional[RepoMapResult]:
    """Sync the index, then render. Returns None when the index is not in use."""
    if not index_available(root):
        return None
    started = time.perf_counter()
    ensure_index(root)
    text, shown = _cached_for(root, focus_files, focus_names, budget_tokens)
    return RepoMapResult(text=text, files=shown, elapsed_ms=(time.perf_counter() - started) * 1000.0)
