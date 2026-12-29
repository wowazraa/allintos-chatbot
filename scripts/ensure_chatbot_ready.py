"""
Ilk kurulumda chatbot vektor verisini idempotent hazirlar.

Docker chatbot-init servisi tarafindan calistirilir:
  1) canonical corporate knowledge import
  2) ham dataset -> processed (kanonik JSON)
  3) fingerprint degistiyse BGE-M3 index rebuild
  4) qa_embeddings'i guncel index'ten --force backfill
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.core.config import load_dotenv

PROCESSED_JSON = ROOT / "data" / "processed" / "chatbot_dataset_augmented.json"
NPZ_FILE = ROOT / "data" / "processed" / "embeddings.npz"
META_FILE = ROOT / "data" / "processed" / "index_meta.json"
FINGERPRINT_FILE = ROOT / "data" / "processed" / ".dataset_fingerprint"
RAW_JSON = ROOT / "data" / "raw" / "chatbot_dataset.json"

MIN_QA_ROWS = 500
MIN_PROCESSED_BYTES = 10_000
DB_RETRY_SECONDS = 120
DB_RETRY_INTERVAL = 3


def _log(msg: str) -> None:
    print(f"[chatbot-init] {msg}", flush=True)


def _run(cmd: list[str], *, label: str) -> int:
    _log(f"{label}...")
    result = subprocess.run(cmd, cwd=str(ROOT))
    if result.returncode != 0:
        _log(f"HATA: {label} basarisiz (exit {result.returncode})")
    return result.returncode


def _qa_count() -> int | None:
    load_dotenv()
    try:
        from app.db.allintos_db import fetch_readonly

        rows = fetch_readonly("SELECT COUNT(*) FROM qa_embeddings")
        return int(rows[0][0])
    except Exception as exc:
        _log(f"DB henuz hazir degil: {exc}")
        return None


def _wait_for_db() -> int:
    deadline = time.time() + DB_RETRY_SECONDS
    while time.time() < deadline:
        count = _qa_count()
        if count is not None:
            return count
        time.sleep(DB_RETRY_INTERVAL)
    _log(f"DB {DB_RETRY_SECONDS}s icinde erisilemedi.")
    return -1


def dataset_fingerprint(raw_path: Path) -> str:
    payload = json.loads(raw_path.read_text(encoding="utf-8"))
    rows = payload.get("kayitlar") or []
    meta = payload.get("meta") if isinstance(payload.get("meta"), dict) else {}
    digest = hashlib.sha256(
        json.dumps(
            {
                "schema_version": meta.get("schema_version"),
                "kayit_sayisi": meta.get("kayit_sayisi"),
                "n": len(rows),
                "size": raw_path.stat().st_size,
            },
            sort_keys=True,
        ).encode("utf-8")
    ).hexdigest()[:16]
    return f"{meta.get('schema_version') or 'unknown'}|{len(rows)}|{digest}"


def _read_stored_fingerprint() -> str:
    if not FINGERPRINT_FILE.is_file():
        return ""
    return FINGERPRINT_FILE.read_text(encoding="utf-8").strip()


def _write_fingerprint(value: str) -> None:
    FINGERPRINT_FILE.parent.mkdir(parents=True, exist_ok=True)
    FINGERPRINT_FILE.write_text(value + "\n", encoding="utf-8")


def _sync_processed_from_raw() -> None:
    PROCESSED_JSON.parent.mkdir(parents=True, exist_ok=True)
    PROCESSED_JSON.write_bytes(RAW_JSON.read_bytes())


def main() -> int:
    _log("Basliyor...")
    if not RAW_JSON.is_file():
        _log(f"HATA: ham dataset yok: {RAW_JSON}")
        return 1

    count = _wait_for_db()
    if count < 0:
        return 1

    code = _run(
        [sys.executable, "-m", "scripts.import_corporate_knowledge"],
        label="Canonical corporate knowledge import",
    )
    if code != 0:
        return code

    fingerprint = dataset_fingerprint(RAW_JSON)
    stored = _read_stored_fingerprint()
    index_ready = NPZ_FILE.is_file() and META_FILE.is_file()
    dataset_changed = fingerprint != stored

    _log(f"dataset fingerprint={fingerprint} stored={stored or '(yok)'} qa_rows={count}")
    _sync_processed_from_raw()
    if PROCESSED_JSON.stat().st_size < MIN_PROCESSED_BYTES:
        _log(f"HATA: processed corpus yok/kucuk: {PROCESSED_JSON}")
        return 1

    if dataset_changed or not index_ready:
        code = _run(
            [sys.executable, "scripts/build_index.py"],
            label="BGE-M3 index (ilk seferde veya dataset degisince 15-45 dk)",
        )
        if code != 0:
            return code

    backfill_cmd = [sys.executable, "-m", "scripts.backfill_allintos_qa_embeddings"]
    if dataset_changed or count < MIN_QA_ROWS:
        backfill_cmd.append("--force")
        _log("qa_embeddings guncel dataset ile yeniden doldurulacak (--force)")

    code = _run(backfill_cmd, label="qa_embeddings backfill")
    if code != 0:
        return code

    final = _qa_count()
    if final is None or final < MIN_QA_ROWS:
        _log(f"Backfill sonrasi yetersiz veri: {final}")
        return 1

    _write_fingerprint(fingerprint)
    _log(f"Hazir — qa_embeddings={final} fingerprint={fingerprint}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
