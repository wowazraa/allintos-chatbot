"""Fill routing answers, mark/drop synthetic wraps, pair EN, diversify sohbet.

  python -m scripts.upgrade_dataset_quality
  python -m scripts.upgrade_dataset_quality --write
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.core.dataset_quality import (  # noqa: E402
    EXTRA_OOD_EN,
    EXTRA_OOD_TR,
    OOD_CEVAP,
    affix_flags,
    has_turkish_letters,
    hizmet_cevap,
    hizmet_kaynak_url,
    is_ascii_twin_text,
    is_augmented_message,
    message_core,
    repair_en_brands,
    sohbet_cevap,
    strip_affixes,
)
from app.core.dataset_schema import canonical_record, compact_ids, normalize_text  # noqa: E402
from app.core.record_types import (  # noqa: E402
    KAYIT_TIPI_FALLBACK,
    KAYIT_TIPI_HIZMET,
    KAYIT_TIPI_SOHBET,
)

RAW = ROOT / "data" / "raw" / "chatbot_dataset.json"
PROCESSED = ROOT / "data" / "processed" / "chatbot_dataset_augmented.json"
CACHE = ROOT / "data" / "processed" / "en_gold_cache.json"


def _load_cache() -> dict[str, str]:
    if CACHE.exists():
        try:
            data = json.loads(CACHE.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                return {str(k): str(v) for k, v in data.items()}
        except json.JSONDecodeError:
            return {}
    return {}


def _save_cache(cache: dict[str, str]) -> None:
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    CACHE.write_text(json.dumps(cache, ensure_ascii=False, indent=2), encoding="utf-8")


def translate_gold(texts: list[str], cache: dict[str, str]) -> dict[str, str]:
    missing = [t for t in texts if t and t not in cache]
    if not missing:
        return cache
    try:
        from deep_translator import GoogleTranslator
    except ImportError:
        print("[!] deep_translator yok — EN altın çiftleri atlanıyor")
        return cache
    translator = GoogleTranslator(source="tr", target="en")
    print(f"[+] {len(missing)} altin TR mesaji cevriliyor...")
    for i, text in enumerate(missing, start=1):
        try:
            en = translator.translate(text) or ""
        except Exception:
            try:
                folded = text.encode("ascii", "ignore").decode()
                en = translator.translate(folded) if folded.strip() else ""
            except Exception:
                en = ""
        if not (en or "").strip():
            continue
        cache[text] = repair_en_brands(en)
        if i % 25 == 0:
            print(f"  ... {i}/{len(missing)}", flush=True)
            _save_cache(cache)
        time.sleep(0.04)
    _save_cache(cache)
    return cache


def _seed_ood(mesaj: str, lang: str) -> dict:
    msg = normalize_text(mesaj)
    return canonical_record(
        {
            "kayit_tipi": KAYIT_TIPI_FALLBACK,
            "intent_code": "ood",
            "lang": lang,
            "mesaj": msg,
            "cevap": OOD_CEVAP[lang],
            "konu_etiketi": "ood",
            "beklenen_mod": "FB",
            "beklenen_sektor": "ood",
            "is_augmented": False,
        },
        keep_id=False,
    )


def upgrade(rows: list[dict], *, translate: bool) -> tuple[list[dict], dict]:
    stats: Counter[str] = Counter()
    kept: list[dict] = []
    first_pass: list[dict] = [canonical_record(rec) for rec in rows]
    safe_cores = {
        message_core(r["mesaj"])
        for r in first_pass
        if not (r["kayit_tipi"] == KAYIT_TIPI_HIZMET and all(affix_flags(r["mesaj"])))
    }

    for rec in first_pass:
        kept.append(rec)

    # ascii twin of a dotted TR original → augmented
    dotted_cores = {
        message_core(r["mesaj"])
        for r in kept
        if r["kayit_tipi"] == KAYIT_TIPI_HIZMET and r["lang"] == "tr" and has_turkish_letters(r["mesaj"])
    }

    for rec in kept:
        if rec["kayit_tipi"] == KAYIT_TIPI_HIZMET:
            rec["is_augmented"] = bool(rec.get("is_augmented"))
            rec["cevap"] = hizmet_cevap(rec.get("beklenen_sektor") or "", rec["lang"])
            rec["kaynak_url"] = hizmet_kaynak_url(rec.get("beklenen_sektor") or "")
            rec["konu_etiketi"] = rec.get("konu_etiketi") or "yonlendirme"
        elif rec["kayit_tipi"] == KAYIT_TIPI_SOHBET:
            rec["cevap"] = sohbet_cevap(rec["mesaj"], rec["lang"], rec.get("konu_etiketi") or "")
            rec["is_augmented"] = False
            stats["sohbet_rewritten"] += 1
        elif rec["kayit_tipi"] == KAYIT_TIPI_FALLBACK:
            rec["cevap"] = rec.get("cevap") or OOD_CEVAP["en" if rec["lang"] == "en" else "tr"]
            rec["kaynak_url"] = ""

    seen = {(r["lang"], r["normalize_mesaj"]) for r in kept}
    for msg in EXTRA_OOD_TR:
        row = _seed_ood(msg, "tr")
        key = (row["lang"], row["normalize_mesaj"])
        if key not in seen:
            kept.append(row)
            seen.add(key)
            stats["ood_added"] += 1
    for msg in EXTRA_OOD_EN:
        row = _seed_ood(msg, "en")
        key = (row["lang"], row["normalize_mesaj"])
        if key not in seen:
            kept.append(row)
            seen.add(key)
            stats["ood_added"] += 1

    # Pair EN→TR by folded core
    tr_by_core: dict[str, list[dict]] = defaultdict(list)
    for rec in kept:
        if rec["kayit_tipi"] == KAYIT_TIPI_HIZMET and rec["lang"] == "tr" and not rec.get("is_augmented"):
            tr_by_core[message_core(rec["mesaj"])].append(rec)
    for rec in kept:
        if rec["kayit_tipi"] != KAYIT_TIPI_HIZMET or rec["lang"] != "en":
            continue
        if rec.get("source_pair_tr_id"):
            continue
        core = message_core(rec["mesaj"])
        cands = tr_by_core.get(core) or []
        if cands:
            rec["source_pair_tr_id"] = cands[0].get("id")
            stats["en_paired"] += 1

    en_cores = {
        message_core(r["mesaj"])
        for r in kept
        if r["kayit_tipi"] == KAYIT_TIPI_HIZMET and r["lang"] == "en"
    }
    gold_tr = [
        r
        for r in kept
        if r["kayit_tipi"] == KAYIT_TIPI_HIZMET
        and r["lang"] == "tr"
        and not r.get("is_augmented")
        and has_turkish_letters(r["mesaj"])
        and message_core(r["mesaj"]) not in en_cores
    ]
    unique_src: dict[str, dict] = {}
    for rec in gold_tr:
        unique_src.setdefault(rec["mesaj"], rec)

    if translate and unique_src:
        cache = translate_gold(list(unique_src), _load_cache())
        next_tmp = -1
        for mesaj, src in unique_src.items():
            en = (cache.get(mesaj) or "").strip()
            if not en:
                stats["en_translate_miss"] += 1
                continue
            en = repair_en_brands(en)
            row = canonical_record(
                {
                    **src,
                    "id": next_tmp,
                    "lang": "en",
                    "mesaj": en,
                    "normalize_mesaj": normalize_text(en).lower(),
                    "cevap": hizmet_cevap(src.get("beklenen_sektor") or "", "en"),
                    "kaynak_url": hizmet_kaynak_url(src.get("beklenen_sektor") or ""),
                    "source_pair_tr_id": src.get("id"),
                    "is_augmented": False,
                }
            )
            next_tmp -= 1
            key = (row["lang"], row["normalize_mesaj"])
            if key in seen:
                stats["en_dup_skip"] += 1
                continue
            seen.add(key)
            kept.append(row)
            stats["en_gold_added"] += 1
    elif unique_src:
        stats["en_gold_needed"] = len(unique_src)

    kept = compact_ids(kept)
    stats["total"] = len(kept)
    stats["augmented"] = sum(1 for r in kept if r.get("is_augmented"))
    stats["hizmet_cevap"] = sum(
        1 for r in kept if r["kayit_tipi"] == KAYIT_TIPI_HIZMET and (r.get("cevap") or "").strip()
    )
    stats["sohbet_unique_cevap"] = len({r["cevap"] for r in kept if r["kayit_tipi"] == KAYIT_TIPI_SOHBET})
    return kept, dict(stats)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--write", action="store_true")
    parser.add_argument(
        "--translate",
        action="store_true",
        help="Google EN gold pairs (off by default — previously shrank TR and inflated EN)",
    )
    args = parser.parse_args()

    doc = json.loads(RAW.read_text(encoding="utf-8"))
    rows = list(doc.get("kayitlar") or [])
    cleaned, stats = upgrade(rows, translate=args.translate)
    print("=== QUALITY ===")
    for key, value in stats.items():
        print(f"  {key}: {value}")
    print("  kayit_tipi", dict(Counter(r["kayit_tipi"] for r in cleaned)))
    print("  lang", dict(Counter(r["lang"] for r in cleaned)))

    if not args.write:
        print("Dry-run. Yazmak için --write")
        return 0

    meta = dict(doc.get("meta") or {})
    meta["kayit_sayisi"] = len(cleaned)
    meta["schema_version"] = "4.4.1"
    meta["quality_upgraded_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    meta["quality_stats"] = stats
    doc["meta"] = meta
    doc["kayitlar"] = cleaned
    payload = json.dumps(doc, ensure_ascii=False, indent=2)
    RAW.write_text(payload, encoding="utf-8")
    PROCESSED.parent.mkdir(parents=True, exist_ok=True)
    PROCESSED.write_text(payload, encoding="utf-8")
    print(f"[OK] {RAW}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
