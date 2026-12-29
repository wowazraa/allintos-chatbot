"""Restore the committed ~7k TR-heavy dataset and keep current corporate rows.

  python -m scripts.restore_committed_dataset
"""

from __future__ import annotations

import json
import subprocess
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.core.dataset_quality import hizmet_cevap, hizmet_kaynak_url, sohbet_cevap  # noqa: E402
from app.core.dataset_schema import canonical_record, compact_ids  # noqa: E402
from app.core.record_types import (  # noqa: E402
    KAYIT_TIPI_FALLBACK,
    KAYIT_TIPI_HIZMET,
    KAYIT_TIPI_KURUMSAL,
    KAYIT_TIPI_SOHBET,
)

RAW = ROOT / "data" / "raw" / "chatbot_dataset.json"
PROCESSED = ROOT / "data" / "processed" / "chatbot_dataset_augmented.json"
REPO = ROOT


def _git_json(rev: str, rel: str) -> dict:
    blob = subprocess.check_output(["git", "show", f"{rev}:{rel}"], cwd=str(REPO))
    return json.loads(blob.decode("utf-8"))


def _fill(rec: dict) -> dict:
    rec = canonical_record(rec, keep_id=False)
    rec["is_augmented"] = bool(rec.get("is_augmented"))
    if rec["kayit_tipi"] == KAYIT_TIPI_HIZMET:
        if not (rec.get("cevap") or "").strip():
            rec["cevap"] = hizmet_cevap(rec.get("beklenen_sektor") or "", rec["lang"])
        if not (rec.get("kaynak_url") or "").strip():
            rec["kaynak_url"] = hizmet_kaynak_url(rec.get("beklenen_sektor") or "")
    elif rec["kayit_tipi"] == KAYIT_TIPI_SOHBET:
        if not (rec.get("cevap") or "").strip():
            rec["cevap"] = sohbet_cevap(rec["mesaj"], rec["lang"], rec.get("konu_etiketi") or "")
    elif rec["kayit_tipi"] == KAYIT_TIPI_FALLBACK:
        rec["kaynak_url"] = ""
    return rec


def restore() -> tuple[list[dict], dict]:
    committed = _git_json("HEAD", "data/raw/chatbot_dataset.json")
    current = json.loads(RAW.read_text(encoding="utf-8"))
    stats: Counter[str] = Counter()
    seen: set[tuple[str, str]] = set()
    out: list[dict] = []

    def add(src: dict, *, keep_cevap: bool) -> None:
        rec = _fill(src)
        if keep_cevap and (src.get("cevap") or "").strip() and rec["kayit_tipi"] == KAYIT_TIPI_KURUMSAL:
            rec["cevap"] = (src.get("cevap") or "").strip()
            rec["kaynak_url"] = src.get("kaynak_url") or rec.get("kaynak_url") or ""
        key = (rec["lang"], rec["normalize_mesaj"])
        if key in seen:
            stats["duplicate_skip"] += 1
            return
        seen.add(key)
        out.append(rec)
        stats[rec["kayit_tipi"]] += 1

    current_rows = list(current.get("kayitlar") or [])
    for rec in current_rows:
        if rec.get("kayit_tipi") == KAYIT_TIPI_KURUMSAL:
            add(rec, keep_cevap=True)
            stats["kurumsal_from_current"] += 1
        elif rec.get("kayit_tipi") == KAYIT_TIPI_SOHBET:
            add(rec, keep_cevap=True)
            stats["sohbet_from_current"] += 1

    for rec in committed.get("kayitlar") or []:
        tip = rec.get("kayit_tipi")
        if tip == KAYIT_TIPI_KURUMSAL:
            stats["committed_kurumsal_skipped"] += 1
            continue
        add(rec, keep_cevap=False)
        stats["from_committed"] += 1

    for rec in current_rows:
        if rec.get("kayit_tipi") == KAYIT_TIPI_FALLBACK:
            add(rec, keep_cevap=True)

    out = compact_ids(out)
    stats["total"] = len(out)
    stats["tr"] = sum(1 for r in out if r["lang"] == "tr")
    stats["en"] = sum(1 for r in out if r["lang"] == "en")
    stats["augmented"] = sum(1 for r in out if r.get("is_augmented"))
    return out, dict(stats)


def main() -> int:
    rows, stats = restore()
    print("=== RESTORE ===")
    for key, value in sorted(stats.items()):
        print(f"  {key}: {value}")
    print("  kayit_tipi", dict(Counter(r["kayit_tipi"] for r in rows)))
    print("  lang", dict(Counter(r["lang"] for r in rows)))

    current = json.loads(RAW.read_text(encoding="utf-8"))
    meta = dict(current.get("meta") or {})
    meta["kayit_sayisi"] = len(rows)
    meta["schema_version"] = "4.4.3"
    meta["restored_from_committed_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    meta["restore_stats"] = stats
    current["meta"] = meta
    current["kayitlar"] = rows
    payload = json.dumps(current, ensure_ascii=False, indent=2) + "\n"
    RAW.write_text(payload, encoding="utf-8")
    PROCESSED.parent.mkdir(parents=True, exist_ok=True)
    PROCESSED.write_text(payload, encoding="utf-8")
    print(f"[OK] {RAW} n={len(rows)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
