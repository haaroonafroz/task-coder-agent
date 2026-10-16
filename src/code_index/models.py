"""Plain data records produced by the parsers and stored by the index."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class Symbol:
    name: str
    qualname: str
    kind: str  # class | function | method | constant
    start_line: int
    end_line: int
    signature: str
    parent: str = ""


@dataclass(frozen=True)
class Ref:
    line: int
    name: str
    kind: str  # call | attr | import | inherit
    enclosing: str = ""


@dataclass(frozen=True)
class ImportRec:
    module: str
    names: str = ""  # comma-joined imported names, "" for a plain import


@dataclass
class ParseResult:
    path: str
    lang: str
    total_lines: int = 0
    symbols: list[Symbol] = field(default_factory=list)
    refs: list[Ref] = field(default_factory=list)
    imports: list[ImportRec] = field(default_factory=list)
    error: str = ""
