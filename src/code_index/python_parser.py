"""Python symbols, references and imports via the standard ``ast`` module."""

from __future__ import annotations

import ast

from src.code_index.models import ImportRec, ParseResult, Ref, Symbol

_SIGNATURE_MAX = 160


def _cut(text: str) -> str:
    text = " ".join(text.split())
    return text if len(text) <= _SIGNATURE_MAX else text[: _SIGNATURE_MAX - 3] + "..."


def _function_signature(node: ast.AST) -> str:
    prefix = "async def" if isinstance(node, ast.AsyncFunctionDef) else "def"
    args = ast.unparse(node.args)  # type: ignore[attr-defined]
    returns = getattr(node, "returns", None)
    suffix = f" -> {ast.unparse(returns)}" if returns is not None else ""
    return _cut(f"{prefix} {node.name}({args}){suffix}")  # type: ignore[attr-defined]


def _class_signature(node: ast.ClassDef) -> str:
    bases = ", ".join(ast.unparse(base) for base in node.bases)
    return _cut(f"class {node.name}({bases})" if bases else f"class {node.name}")


def _symbols(tree: ast.Module) -> list[Symbol]:
    out: list[Symbol] = []
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            out.append(Symbol(
                name=node.name, qualname=node.name, kind="function",
                start_line=node.lineno, end_line=node.end_lineno or node.lineno,
                signature=_function_signature(node),
            ))
        elif isinstance(node, ast.ClassDef):
            out.append(Symbol(
                name=node.name, qualname=node.name, kind="class",
                start_line=node.lineno, end_line=node.end_lineno or node.lineno,
                signature=_class_signature(node),
            ))
            for member in node.body:
                if isinstance(member, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    out.append(Symbol(
                        name=member.name, qualname=f"{node.name}.{member.name}", kind="method",
                        start_line=member.lineno, end_line=member.end_lineno or member.lineno,
                        signature=_function_signature(member), parent=node.name,
                    ))
        elif isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id.isupper():
                    out.append(Symbol(
                        name=target.id, qualname=target.id, kind="constant",
                        start_line=node.lineno, end_line=node.end_lineno or node.lineno,
                        signature=_cut(f"{target.id} = ..."),
                    ))
    return out


class _RefCollector(ast.NodeVisitor):
    def __init__(self) -> None:
        self.scope: list[str] = []
        self.refs: list[Ref] = []
        self.imports: list[ImportRec] = []

    def _enclosing(self) -> str:
        return ".".join(self.scope)

    def _visit_body(self, body: list[ast.stmt]) -> None:
        for stmt in body:
            self.visit(stmt)

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        for base in node.bases:
            name = _name_of(base)
            if name:
                self.refs.append(Ref(line=node.lineno, name=name, kind="inherit", enclosing=self._enclosing()))
        self.scope.append(node.name)
        self._visit_body(node.body)
        self.scope.pop()

    def _visit_function(self, node: ast.AST) -> None:
        self.scope.append(node.name)  # type: ignore[attr-defined]
        self._visit_body(node.body)  # type: ignore[attr-defined]
        self.scope.pop()

    visit_FunctionDef = _visit_function
    visit_AsyncFunctionDef = _visit_function

    def visit_Call(self, node: ast.Call) -> None:
        func = node.func
        if isinstance(func, ast.Name):
            self.refs.append(Ref(line=node.lineno, name=func.id, kind="call", enclosing=self._enclosing()))
        elif isinstance(func, ast.Attribute):
            self.refs.append(Ref(line=node.lineno, name=func.attr, kind="attr", enclosing=self._enclosing()))
        self.generic_visit(node)

    def visit_Import(self, node: ast.Import) -> None:
        for alias in node.names:
            self.imports.append(ImportRec(module=alias.name))
            self.refs.append(Ref(line=node.lineno, name=alias.name.split(".")[-1], kind="import",
                                 enclosing=self._enclosing()))

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        module = "." * (node.level or 0) + (node.module or "")
        names = [alias.name for alias in node.names]
        self.imports.append(ImportRec(module=module, names=",".join(names)))
        for name in names:
            if name != "*":
                self.refs.append(Ref(line=node.lineno, name=name, kind="import", enclosing=self._enclosing()))


def _name_of(node: ast.expr) -> str:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return node.attr
    return ""


def parse_python(path_rel: str, source: str) -> ParseResult:
    """Parse one Python file. Never raises; a syntax error yields an empty result with ``error``."""
    total = len(source.splitlines())
    try:
        tree = ast.parse(source, filename=path_rel)
    except (SyntaxError, ValueError) as exc:
        return ParseResult(path=path_rel, lang="python", total_lines=total, error=f"parse error: {exc}")
    collector = _RefCollector()
    collector.visit(tree)
    return ParseResult(
        path=path_rel,
        lang="python",
        total_lines=total,
        symbols=_symbols(tree),
        refs=collector.refs,
        imports=collector.imports,
    )
