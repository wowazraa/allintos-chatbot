"""
TR kayitlari icin eksik EN cevirilerini uretir (fazla EN kayitlari korunur).

  python -m scripts.sync_en_dataset --dry-run
  python -m scripts.sync_en_dataset --write
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from collections import defaultdict
from copy import deepcopy
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.clean_dataset import audit_en_tr_parity, print_parity  # noqa: E402
from scripts.data_augmented import _max_numeric_id, to_ascii  # noqa: E402

RAW = ROOT / "data" / "raw" / "chatbot_dataset.json"

_WS = re.compile(r"\s+")


def _normalize(text: str) -> str:
    return _WS.sub(" ", (text or "").strip()).casefold()


def _is_kurumsal(rec: dict) -> bool:
    return (rec.get("konu_etiketi") or "").startswith("kurumsal")


def _is_hizmet(rec: dict) -> bool:
    return (rec.get("beklenen_sektor") or "") in (
        "saglik",
        "turizm",
        "egitim",
        "bilisim",
        "eglence",
    ) and not _is_kurumsal(rec)


def _translator():
    from deep_translator import GoogleTranslator

    return GoogleTranslator(source="tr", target="en")


def translate_text(
    text: str,
    *,
    cache: dict[str, str],
    delay: float = 0.02,
    counter: list[int] | None = None,
) -> str:
    key = (text or "").strip()
    if not key:
        return ""
    if key in cache:
        return cache[key]
    en = _translator().translate(key)
    cache[key] = en
    if counter is not None:
        counter[0] += 1
        if counter[0] % 25 == 0:
            print(f"  ... {counter[0]} ceviri tamam", flush=True)
    if delay:
        time.sleep(delay)
    return en


def _mesaj_slot(mesaj: str) -> str:
    m = _normalize(mesaj)
    if "nedir" in m or "ne demek" in m:
        return "def_nedir"
    if "kisaca" in m or "anlat" in m or "acikla" in m:
        return "def_explain"
    if "ne ise yarar" in m or "ne işe yarar" in m.replace("i̇", "i"):
        return "def_purpose"
    if "nasil" in m or "nasıl" in (mesaj or "").lower():
        return "how"
    if "?" in mesaj:
        return "question"
    return "other"


def _unmatched_tr_in_group(recs: list[dict]) -> list[dict]:
    tr_list = sorted(
        [r for r in recs if (r.get("lang") or "").startswith("tr")],
        key=lambda r: _mesaj_slot(r.get("mesaj") or ""),
    )
    en_list = sorted(
        [r for r in recs if (r.get("lang") or "").startswith("en")],
        key=lambda r: _mesaj_slot(r.get("mesaj") or ""),
    )
    used_en: set[int] = set()
    unmatched: list[dict] = []

    for tr in tr_list:
        slot = _mesaj_slot(tr.get("mesaj") or "")
        match_idx = None
        for i, en in enumerate(en_list):
            if i in used_en:
                continue
            if _mesaj_slot(en.get("mesaj") or "") == slot:
                match_idx = i
                break
        if match_idx is not None:
            used_en.add(match_idx)
        else:
            unmatched.append(tr)

    return unmatched


def _pick_en_cevap(group: list[dict], tr: dict) -> str:
    en_cevaps = [
        (r.get("cevap") or "").strip()
        for r in group
        if (r.get("lang") or "").startswith("en") and (r.get("cevap") or "").strip()
    ]
    if en_cevaps:
        return en_cevaps[0]
    return (tr.get("cevap") or "").strip()


def _en_index(hizmet_en: list[dict]) -> dict[str, set[str]]:
    by_sector: dict[str, set[str]] = defaultdict(set)
    for r in hizmet_en:
        sec = r.get("beklenen_sektor") or ""
        by_sector[sec].add(_normalize(r.get("mesaj") or ""))
    return by_sector


def build_missing_en(rows: list[dict]) -> tuple[list[dict], dict, dict[str, str]]:
    cache: dict[str, str] = {}
    counter = [0]
    print("\n[+] EN cevirileri uretiliyor...", flush=True)

    def _tr(text: str) -> str:
        return translate_text(text, cache=cache, counter=counter)

    stats = defaultdict(int)
    next_id = _max_numeric_id(rows) + 1
    new_rows: list[dict] = []

    by_konu: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        if _is_kurumsal(r):
            by_konu[r.get("konu_etiketi") or ""].append(r)

    for konu, group in sorted(by_konu.items()):
        unmatched_tr = _unmatched_tr_in_group(group)
        for tr in unmatched_tr:
            en_mesaj = _tr(tr.get("mesaj") or "")
            en_cevap = _pick_en_cevap(group, tr)
            if not en_cevap:
                en_cevap = _tr(tr.get("cevap") or "")

            rec = {
                "id": next_id,
                "mesaj": en_mesaj,
                "lang": "en",
                "beklenen_mod": tr.get("beklenen_mod") or "BILGI",
                "zorluk": tr.get("zorluk") or konu,
                "normalize_mesaj": _normalize(en_mesaj),
                "ham_mesaj": en_mesaj,
                "cevap": en_cevap,
                "kaynak_url": tr.get("kaynak_url") or "",
                "konu_etiketi": konu,
                "source_pair_tr_id": tr.get("id"),
            }
            new_rows.append(rec)
            next_id += 1
            stats["kurumsal_en_added"] += 1

    hizmet_en = [r for r in rows if _is_hizmet(r) and (r.get("lang") or "").startswith("en")]
    en_by_sector = _en_index(hizmet_en)

    for tr in rows:
        if not _is_hizmet(tr) or not (tr.get("lang") or "").startswith("tr"):
            continue
        sector = tr.get("beklenen_sektor") or ""
        en_mesaj = _tr(tr.get("mesaj") or "")
        norm_en = _normalize(en_mesaj)
        if norm_en in en_by_sector.get(sector, set()):
            stats["hizmet_en_skipped_existing"] += 1
            continue
        # ASCII ikiz zaten varsa atla
        ascii_key = _normalize(to_ascii(tr.get("mesaj") or ""))
        if ascii_key in en_by_sector.get(sector, set()):
            stats["hizmet_en_skipped_ascii"] += 1
            continue

        rec = {
            "id": next_id,
            "mesaj": en_mesaj,
            "lang": "en",
            "beklenen_sektor": sector,
            "beklenen_mod": tr.get("beklenen_mod") or "K2",
            "zorluk": tr.get("zorluk") or "dogrudan",
            "normalize_mesaj": norm_en,
            "ham_mesaj": en_mesaj,
            "source_pair_tr_id": tr.get("id"),
        }
        new_rows.append(rec)
        en_by_sector[sector].add(norm_en)
        next_id += 1
        stats["hizmet_en_added"] += 1

    return new_rows, dict(stats), cache


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--write", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    if not RAW.exists():
        print(f"YOK: {RAW}")
        return 1

    doc = json.loads(RAW.read_text(encoding="utf-8"))
    rows = list(doc.get("kayitlar") or [])

    print("=== ONCE ===")
    print_parity(audit_en_tr_parity(rows))

    new_rows, stats, cache = build_missing_en(rows)
    print(f"\n=== YENI EN KAYIT: {len(new_rows)} ===")
    for k, v in sorted(stats.items()):
        print(f"  {k}: {v}")
    print(f"  translation_cache: {len(cache)}")

    if new_rows:
        print("\nOrnekler:")
        for r in new_rows[:5]:
            print(f"  id={r['id']} lang=en mesaj={r.get('mesaj','')[:70]}")

    if args.write and new_rows:
        merged = rows + new_rows
        doc["kayitlar"] = merged
        meta = dict(doc.get("meta") or {})
        meta["en_sync"] = {"added": len(new_rows), **stats}
        doc["meta"] = meta
        RAW.write_text(json.dumps(doc, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\n[OK] {RAW} (+{len(new_rows)} EN)")
        print("\n=== SONRA ===")
        print_parity(audit_en_tr_parity(merged))

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
