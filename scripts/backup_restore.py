"""Kurumsal RAG Asistanı — PostgreSQL 16 + pgvector yedekleme, bütünlük ve izole geri yükleme CLI'ı.

Kullanım:
  python scripts/backup_restore.py backup --container <pg_container> --out-dir <dir>
  python scripts/backup_restore.py verify --backup <file.sql>
  python scripts/backup_restore.py drill  --container <pg_container> --backup <file.sql>

Güvenlik: Mevcut canlı veritabanını veya Docker volume'unu ASLA silmez; geri yükleme tatbikatı
geçici bir izole veritabanı oluşturur, tabloları doğrular ve yalnız o geçici veritabanını kaldırır.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import time
from uuid import uuid4
from pathlib import Path


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def cmd_backup(container: str, db_user: str, db_name: str, out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    ts = time.strftime("%Y%m%d_%H%M%S")
    dump_path = out_dir / f"rag_backup_{ts}.sql"
    t0 = time.perf_counter()
    res = subprocess.run(
        ["docker", "exec", container, "pg_dump", "-U", db_user, "-d", db_name, "--clean", "--if-exists"],
        capture_output=True,
        check=True,
    )
    dump_path.write_bytes(res.stdout)
    elapsed = round(time.perf_counter() - t0, 2)
    digest = _sha256(dump_path)
    manifest = {
        "file": dump_path.name,
        "size_bytes": dump_path.stat().st_size,
        "sha256": digest,
        "db_name": db_name,
        "elapsed_seconds": elapsed,
    }
    manifest_path = dump_path.with_suffix(".manifest.json")
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps({"action": "backup", **manifest}, indent=2))
    return dump_path


def cmd_verify(backup_file: Path) -> bool:
    manifest_path = backup_file.with_suffix(".manifest.json")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    actual = _sha256(backup_file)
    ok = actual == manifest["sha256"] and backup_file.stat().st_size == manifest["size_bytes"]
    print(json.dumps({"action": "verify", "ok": ok, "sha256_match": actual == manifest["sha256"]}, indent=2))
    if not ok:
        raise SystemExit(1)
    return True


def cmd_drill(container: str, db_user: str, backup_file: Path) -> dict:
    cmd_verify(backup_file)
    drill_db = f"rag_restore_drill_{uuid4().hex}"
    t0 = time.perf_counter()
    created = False
    try:
        subprocess.run(
            ["docker", "exec", container, "psql", "-U", db_user, "-d", "postgres", "-v", "ON_ERROR_STOP=1",
             "-c", f"CREATE DATABASE {drill_db}"],
            check=True,
            capture_output=True,
        )
        created = True
        subprocess.run(
            ["docker", "exec", "-i", container, "psql", "-U", db_user, "-d", drill_db, "-v", "ON_ERROR_STOP=1"],
            input=backup_file.read_bytes(),
            check=True,
            capture_output=True,
        )
        counts_sql = (
            "SELECT 'tenants', count(*) FROM tenants "
            "UNION ALL SELECT 'documents', count(*) FROM documents "
            "UNION ALL SELECT 'document_chunks', count(*) FROM document_chunks "
            "UNION ALL SELECT 'users', count(*) FROM users "
            "UNION ALL SELECT 'memberships', count(*) FROM memberships "
            "UNION ALL SELECT 'audit_logs', count(*) FROM audit_logs "
            "UNION ALL SELECT 'usage_logs', count(*) FROM usage_logs;"
        )
        q = subprocess.run(
            ["docker", "exec", container, "psql", "-U", db_user, "-d", drill_db, "-AtF", "=", "-c", counts_sql],
            check=True,
            capture_output=True,
            text=True,
        )
        counts = dict(line.split("=", 1) for line in q.stdout.strip().splitlines() if "=" in line)
        elapsed = round(time.perf_counter() - t0, 2)
        result = {"action": "isolated_restore_drill", "ok": True, "drill_db": drill_db, "elapsed_seconds": elapsed, "row_counts": counts}
        print(json.dumps(result, indent=2))
        return result
    finally:
        if created:
            subprocess.run(
                ["docker", "exec", container, "psql", "-U", db_user, "-d", "postgres", "-c",
                 f"DROP DATABASE {drill_db}"],
                capture_output=True,
                check=True,
            )


def main() -> None:
    p = argparse.ArgumentParser(description="Kurumsal RAG PostgreSQL 16 yedekleme ve izole geri yükleme")
    sub = p.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("backup")
    b.add_argument("--container", required=True)
    b.add_argument("--user", default="rag_admin")
    b.add_argument("--db", default="rag")
    b.add_argument("--out-dir", type=Path, default=Path("backups"))

    v = sub.add_parser("verify")
    v.add_argument("--backup", type=Path, required=True)

    d = sub.add_parser("drill")
    d.add_argument("--container", required=True)
    d.add_argument("--user", default="rag_admin")
    d.add_argument("--backup", type=Path, required=True)

    args = p.parse_args()
    if args.cmd == "backup":
        cmd_backup(args.container, args.user, args.db, args.out_dir)
    elif args.cmd == "verify":
        cmd_verify(args.backup)
    elif args.cmd == "drill":
        cmd_drill(args.container, args.user, args.backup)


if __name__ == "__main__":
    main()
