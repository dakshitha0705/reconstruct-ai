"""Versioned SQL migrations (``database/migrations/NNNN_name.sql``), applied in name order.

``python -m rai_backend.migrate`` (uses ``RAI_DATABASE_URL``). Applied names are recorded in
``schema_migrations``; everything pending runs in one transaction under an advisory lock, so an
API and a worker starting together cannot both apply them, and a failing migration leaves
nothing half-applied. On plain Postgres (tests, local pgserver) the Supabase ``auth`` and
``storage`` stand-ins (``database/local/supabase_stubs.sql``) are created first; a Supabase
database already has both.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import psycopg

DATABASE_DIR = Path(__file__).resolve().parents[2] / "database"
LOCK_ID = 7_301_013  # pg_advisory_xact_lock key for migrations


def _first(row: object) -> object:
    """First column of a row from either a tuple or a dict row factory."""
    return next(iter(row.values())) if isinstance(row, dict) else row[0]  # type: ignore[index]


def pending(conn: psycopg.Connection, root: Path = DATABASE_DIR) -> list[Path]:
    done = {_first(r) for r in conn.execute("SELECT name FROM schema_migrations").fetchall()}
    return [f for f in sorted((root / "migrations").glob("*.sql")) if f.name not in done]


def apply(conn: psycopg.Connection, root: Path = DATABASE_DIR) -> list[str]:
    """Apply pending migrations; returns their names."""
    with conn.transaction():
        conn.execute("SELECT pg_advisory_xact_lock(%s)", (LOCK_ID,))
        if _first(conn.execute("SELECT to_regnamespace('auth') IS NULL").fetchone()):
            conn.execute((root / "local" / "supabase_stubs.sql").read_text(encoding="utf-8"))
        conn.execute("""
            CREATE TABLE IF NOT EXISTS schema_migrations (
                name       text PRIMARY KEY,
                applied_at timestamptz NOT NULL DEFAULT now());
            ALTER TABLE schema_migrations ENABLE ROW LEVEL SECURITY;
            REVOKE ALL ON schema_migrations FROM anon, authenticated;
        """)
        names = []
        for f in pending(conn, root):
            conn.execute(f.read_text(encoding="utf-8"))
            conn.execute("INSERT INTO schema_migrations (name) VALUES (%s)", (f.name,))
            names.append(f.name)
    return names


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m rai_backend.migrate")
    p.add_argument("--database-url", default=os.environ.get("RAI_DATABASE_URL", ""),
                   help="Postgres URI (default RAI_DATABASE_URL)")
    args = p.parse_args(argv)
    if not args.database_url:
        print("error: set RAI_DATABASE_URL or pass --database-url")
        return 2
    with psycopg.connect(args.database_url, autocommit=True) as conn:
        names = apply(conn)
    print("applied: " + (", ".join(names) if names else "nothing (up to date)"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
