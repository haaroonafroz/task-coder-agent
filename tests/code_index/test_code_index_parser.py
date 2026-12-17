"""Python parser for the code index: symbols, refs, imports, error tolerance."""

from __future__ import annotations

from src.code_index.python_parser import parse_python

SOURCE = '''import os
from pkg.mod import Thing as _t
MAX_SIZE = 3


class Worker(Base):
    def run(self, item):
        return helper(item)


async def helper(a, b=2) -> int:
    return self_thing.run(a)
'''


def test_symbols_have_kinds_lines_and_signatures() -> None:
    parsed = parse_python("a.py", SOURCE)
    by_name = {s.qualname: s for s in parsed.symbols}
    assert by_name["MAX_SIZE"].kind == "constant"
    assert by_name["Worker"].kind == "class"
    assert by_name["Worker"].signature == "class Worker(Base)"
    assert by_name["Worker.run"].kind == "method"
    assert by_name["Worker.run"].parent == "Worker"
    assert by_name["Worker.run"].signature == "def run(self, item)"
    helper = by_name["helper"]
    assert helper.kind == "function"
    assert helper.signature == "async def helper(a, b=2) -> int"
    assert helper.start_line == 11 and helper.end_line == 12


def test_references_carry_enclosing_scope() -> None:
    parsed = parse_python("a.py", SOURCE)
    refs = {(r.name, r.kind, r.enclosing) for r in parsed.refs}
    assert ("Base", "inherit", "") in refs
    assert ("helper", "call", "Worker.run") in refs
    assert ("run", "attr", "helper") in refs


def test_imports_are_recorded() -> None:
    parsed = parse_python("a.py", SOURCE)
    modules = {(i.module, i.names) for i in parsed.imports}
    assert ("os", "") in modules
    assert ("pkg.mod", "Thing") in modules
    assert any(r.name == "Thing" and r.kind == "import" for r in parsed.refs)


def test_syntax_error_is_tolerated() -> None:
    parsed = parse_python("broken.py", "def oops(:\n")
    assert parsed.error.startswith("parse error")
    assert parsed.symbols == [] and parsed.refs == []
