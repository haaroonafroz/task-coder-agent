"""SQLite storage for the code index (one database per workspace)."""

from __future__ import annotations

import sqlite3
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, Optional

from src.code_index.models import ImportRec, ParseResult, Ref, Symbol

SCHEMA_VERSION = "1"

_SCHEMA = """
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT);
CREATE TABLE IF NOT EXISTS files (
    path TEXT PRIMARY KEY, sha1 TEXT, mtime REAL, size INT,
    lang TEXT, total_lines INT, error TEXT
);
CREATE TABLE IF NOT EXISTS symbols (
    id INTEGER PRIMARY KEY, path TEXT, name TEXT, qualname TEXT, kind TEXT,
    start_line INT, end_line INT, signature TEXT, parent TEXT
);
CREATE TABLE IF NOT EXISTS refs (
    path TEXT, line INT, name TEXT, kind TEXT, enclosing TEXT
);
CREATE TABLE IF NOT EXISTS imports (path TEXT, module TEXT, names TEXT);
CREATE INDEX IF NOT EXISTS idx_sym_name ON symbols(name);
CREATE INDEX IF NOT EXISTS idx_sym_path ON symbols(path);
CREATE INDEX IF NOT EXISTS idx_ref_name ON refs(name);
CREATE INDEX IF NOT EXISTS idx_ref_path ON refs(path);
CREATE INDEX IF NOT EXISTS idx_imp_path ON imports(path);
"""


@dataclass(frozen=True)
class FileRecord:
    path: str
    sha1: str
    mtime: float
    size: int
    total_lines: int
    error: str


class IndexStore:
    """Each public call opens its own connection, so API threads never share one."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        db_path.parent.mkdir(parents=True, exist_ok=True)
        with closing(self._connect()) as conn:
            conn.executescript(_SCHEMA)
            conn.execute("INSERT OR IGNORE INTO meta(key, value) VALUES ('schema_version', ?)", (SCHEMA_VERSION,))
            conn.execute("INSERT OR IGNORE INTO meta(key, value) VALUES ('version', '0')")
            conn.commit()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=10)
        conn.execute("PRAGMA journal_mode=WAL")
        return conn

    def version(self) -> int:
        with closing(self._connect()) as conn:
            row = conn.execute("SELECT value FROM meta WHERE key='version'").fetchone()
        return int(row[0]) if row else 0

    def list_files(self) -> dict[str, FileRecord]:
        with closing(self._connect()) as conn:
            rows = conn.execute(
                "SELECT path, sha1, mtime, size, total_lines, error FROM files"
            ).fetchall()
        return {r[0]: FileRecord(r[0], r[1], r[2], r[3], r[4] or 0, r[5] or "") for r in rows}

    def replace_file(self, parsed: ParseResult, *, sha1: str, mtime: float, size: int) -> None:
        with closing(self._connect()) as conn:
            _delete_rows(conn, parsed.path)
            conn.execute("DELETE FROM files WHERE path=?", (parsed.path,))
            conn.execute(
                "INSERT INTO files(path, sha1, mtime, size, lang, total_lines, error) VALUES (?,?,?,?,?,?,?)",
                (parsed.path, sha1, mtime, size, parsed.lang, parsed.total_lines, parsed.error),
            )
            conn.executemany(
                "INSERT INTO symbols(path, name, qualname, kind, start_line, end_line, signature, parent) "
                "VALUES (?,?,?,?,?,?,?,?)",
                [(parsed.path, s.name, s.qualname, s.kind, s.start_line, s.end_line, s.signature, s.parent)
                 for s in parsed.symbols],
            )
            conn.executemany(
                "INSERT INTO refs(path, line, name, kind, enclosing) VALUES (?,?,?,?,?)",
                [(parsed.path, r.line, r.name, r.kind, r.enclosing) for r in parsed.refs],
            )
            conn.executemany(
                "INSERT INTO imports(path, module, names) VALUES (?,?,?)",
                [(parsed.path, i.module, i.names) for i in parsed.imports],
            )
            _bump(conn)
            conn.commit()

    def touch_file(self, path: str, *, mtime: float, size: int) -> None:
        """Record new stat info for a file whose content hash did not change."""
        with closing(self._connect()) as conn:
            conn.execute("UPDATE files SET mtime=?, size=? WHERE path=?", (mtime, size, path))
            conn.commit()

    def delete_file(self, path: str) -> None:
        with closing(self._connect()) as conn:
            _delete_rows(conn, path)
            conn.execute("DELETE FROM files WHERE path=?", (path,))
            _bump(conn)
            conn.commit()

    def symbols_named(self, name: str, kind: Optional[str] = None) -> list[Symbol]:
        sql = ("SELECT name, qualname, kind, start_line, end_line, signature, parent, path FROM symbols "
               "WHERE (name=? OR qualname=? OR qualname LIKE ?)")
        args: list = [name, name, f"%.{name}"]
        if kind:
            sql += " AND kind=?"
            args.append(kind)
        with closing(self._connect()) as conn:
            rows = conn.execute(sql + " ORDER BY path, start_line", args).fetchall()
        return [_symbol_row(r) for r in rows]

    def locate(self, name: str, kind: Optional[str] = None) -> list[tuple[str, Symbol]]:
        """Like ``symbols_named`` but keeps each symbol's file path."""
        sql = ("SELECT name, qualname, kind, start_line, end_line, signature, parent, path FROM symbols "
               "WHERE (name=? OR qualname=? OR qualname LIKE ?)")
        args: list = [name, name, f"%.{name}"]
        if kind:
            sql += " AND kind=?"
            args.append(kind)
        with closing(self._connect()) as conn:
            rows = conn.execute(sql + " ORDER BY path, start_line", args).fetchall()
        return [(row[7], _symbol_row(row)) for row in rows]

    def symbols_in_file(self, path: str) -> list[Symbol]:
        with closing(self._connect()) as conn:
            rows = conn.execute(
                "SELECT name, qualname, kind, start_line, end_line, signature, parent, path FROM symbols "
                "WHERE path=? ORDER BY start_line", (path,)
            ).fetchall()
        return [_symbol_row(r) for r in rows]

    def refs_named(self, name: str) -> list[tuple[str, Ref]]:
        with closing(self._connect()) as conn:
            rows = conn.execute(
                "SELECT path, line, name, kind, enclosing FROM refs WHERE name=? ORDER BY path, line",
                (name,),
            ).fetchall()
        return [(r[0], Ref(line=r[1], name=r[2], kind=r[3], enclosing=r[4] or "")) for r in rows]

    def imports_of(self, path: str) -> list[ImportRec]:
        with closing(self._connect()) as conn:
            rows = conn.execute("SELECT module, names FROM imports WHERE path=?", (path,)).fetchall()
        return [ImportRec(module=r[0], names=r[1] or "") for r in rows]

    def all_symbols(self) -> Iterator[tuple[str, Symbol]]:
        with closing(self._connect()) as conn:
            rows = conn.execute(
                "SELECT name, qualname, kind, start_line, end_line, signature, parent, path FROM symbols"
            ).fetchall()
        for row in rows:
            yield row[7], _symbol_row(row)

    def all_refs(self) -> Iterator[tuple[str, Ref]]:
        with closing(self._connect()) as conn:
            rows = conn.execute("SELECT path, line, name, kind, enclosing FROM refs").fetchall()
        for r in rows:
            yield r[0], Ref(line=r[1], name=r[2], kind=r[3], enclosing=r[4] or "")


def _symbol_row(row) -> Symbol:
    return Symbol(name=row[0], qualname=row[1], kind=row[2], start_line=row[3], end_line=row[4],
                  signature=row[5] or "", parent=row[6] or "")


def _delete_rows(conn: sqlite3.Connection, path: str) -> None:
    for table in ("symbols", "refs", "imports"):
        conn.execute(f"DELETE FROM {table} WHERE path=?", (path,))


def _bump(conn: sqlite3.Connection) -> None:
    conn.execute("UPDATE meta SET value = CAST(CAST(value AS INTEGER) + 1 AS TEXT) WHERE key='version'")
