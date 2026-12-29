"""Add TR/EN hizmet wraps without deleting existing rows or touching corporate copy.

  python -m scripts.diversify_dataset
"""

from __future__ import annotations

import json
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.core.dataset_quality import (  # noqa: E402
    hizmet_cevap,
    hizmet_kaynak_url,
    message_core,
    repair_oem_mojibake,
    strip_affixes,
)
from app.core.dataset_schema import canonical_record, compact_ids, normalize_text  # noqa: E402
from app.core.record_types import KAYIT_TIPI_HIZMET  # noqa: E402

RAW = ROOT / "data" / "raw" / "chatbot_dataset.json"
PROCESSED = ROOT / "data" / "processed" / "chatbot_dataset_augmented.json"
CACHE = ROOT / "data" / "processed" / "en_gold_cache.json"

TR_PREFIXES = (
    "lütfen",
    "acil olarak",
    "şirketimiz için",
    "kurumsal düzeyde",
    "bize",
    "hızlıca",
    "merhaba",
)
TR_SUFFIXES = (
    "entegrasyonu istiyoruz",
    "yazılımı gerekiyor",
    "çözümüne ihtiyacımız var",
    "sistemi lazım",
    "altyapısı kurulacak",
    "arıyoruz",
    "yapıyor musunuz",
)
EN_PREFIXES = (
    "please",
    "we need",
    "we are looking for",
    "for our company",
    "urgently",
)
EN_SUFFIXES = (
    "for our company",
    "as soon as possible",
    "please help",
    "we need the solution",
)


def _load_cache() -> dict[str, str]:
    if not CACHE.exists():
        return {}
    try:
        data = json.loads(CACHE.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return {}
    out: dict[str, str] = {}
    if isinstance(data, dict):
        for key, value in data.items():
            k = repair_oem_mojibake(str(key)).strip()
            v = repair_oem_mojibake(str(value)).strip()
            if k and v:
                out[k] = v
    return out


def _save_cache(cache: dict[str, str]) -> None:
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    CACHE.write_text(json.dumps(cache, ensure_ascii=False, indent=2), encoding="utf-8")


def _translate_missing(texts: list[str], cache: dict[str, str]) -> dict[str, str]:
    missing = [t for t in texts if t and t not in cache]
    if not missing:
        return cache
    try:
        from deep_translator import GoogleTranslator
    except ImportError:
        print("[!] deep_translator yok — mevcut EN cekirdeklerle devam")
        return cache
    translator = GoogleTranslator(source="tr", target="en")
    print(f"[+] {len(missing)} TR cekirdek EN'ye cevriliyor...")
    for i, text in enumerate(missing, start=1):
        try:
            en = (translator.translate(text) or "").strip()
        except Exception:
            en = ""
        if en:
            cache[text] = en
        if i % 20 == 0:
            print(f"  ... {i}/{len(missing)}", flush=True)
            _save_cache(cache)
        time.sleep(0.03)
    _save_cache(cache)
    return cache


def _compose(prefix: str | None, core: str, suffix: str | None) -> str:
    parts = [p for p in (prefix, core, suffix) if p]
    return normalize_text(" ".join(parts))


def _hizmet_row(src: dict, mesaj: str, lang: str, varyant: str, *, pair_id: int | None) -> dict:
    rec = canonical_record(
        {
            **src,
            "id": None,
            "kayit_tipi": KAYIT_TIPI_HIZMET,
            "lang": lang,
            "mesaj": mesaj,
            "normalize_mesaj": mesaj.lower(),
            "cevap": hizmet_cevap(src.get("beklenen_sektor") or "", lang),
            "kaynak_url": hizmet_kaynak_url(src.get("beklenen_sektor") or ""),
            "varyant": varyant,
            "is_augmented": True,
            "source_pair_tr_id": pair_id,
            "zorluk": "cesitlendirme",
        },
        keep_id=False,
    )
    rec["is_augmented"] = True
    rec["cevap"] = hizmet_cevap(rec.get("beklenen_sektor") or "", lang)
    rec["kaynak_url"] = hizmet_kaynak_url(rec.get("beklenen_sektor") or "")
    return rec


def diversify(rows: list[dict]) -> tuple[list[dict], dict]:
    stats: Counter[str] = Counter()
    seen = {(r.get("lang"), (r.get("normalize_mesaj") or "").strip().lower()) for r in rows}
    hizmet = [r for r in rows if r.get("kayit_tipi") == KAYIT_TIPI_HIZMET]
    by_core_tr: dict[str, dict] = {}
    by_core_en: dict[str, dict] = {}
    en_cores: set[str] = set()

    for rec in hizmet:
        core = message_core(rec.get("mesaj") or "")
        if not core:
            continue
        stripped, _, _ = strip_affixes(rec.get("mesaj") or "")
        if rec.get("lang") == "tr":
            if core not in by_core_tr or not rec.get("is_augmented"):
                by_core_tr[core] = {**rec, "_surface": stripped or rec.get("mesaj")}
        else:
            en_cores.add(core)
            if core not in by_core_en or not rec.get("is_augmented"):
                by_core_en[core] = {**rec, "_surface": stripped or rec.get("mesaj")}

    cache = _load_cache()
    need_en = []
    for core, src in by_core_tr.items():
        surface = (src.get("_surface") or src.get("mesaj") or "").strip()
        if core not in en_cores and surface and surface not in cache:
            need_en.append(surface)
    cache = _translate_missing(need_en, cache)

    added: list[dict] = []

    def try_add(src: dict, mesaj: str, lang: str, varyant: str, pair_id: int | None) -> None:
        mesaj = normalize_text(mesaj)
        if not mesaj:
            return
        key = (lang, mesaj.lower())
        if key in seen:
            stats["skip_existing"] += 1
            return
        seen.add(key)
        added.append(_hizmet_row(src, mesaj, lang, varyant, pair_id=pair_id))
        stats[f"added_{lang}_{varyant}"] += 1

    for core, src in by_core_tr.items():
        surface = (src.get("_surface") or src.get("mesaj") or "").strip()
        pair = src.get("id") if isinstance(src.get("id"), int) else None
        for prefix in TR_PREFIXES:
            try_add(src, _compose(prefix, surface, None), "tr", "prefix", pair)
        for suffix in TR_SUFFIXES:
            try_add(src, _compose(None, surface, suffix), "tr", "suffix", pair)
        en = (cache.get(surface) or "").strip()
        if en and core not in en_cores:
            try_add(src, en, "en", "duz", pair)
            en_cores.add(core)
            by_core_en.setdefault(core, {**src, "_surface": en, "lang": "en"})

    for core, src in by_core_en.items():
        surface = (src.get("_surface") or src.get("mesaj") or "").strip()
        pair = src.get("source_pair_tr_id") if isinstance(src.get("source_pair_tr_id"), int) else src.get("id")
        if not isinstance(pair, int):
            pair = None
        for prefix in EN_PREFIXES:
            try_add(src, _compose(prefix, surface, None), "en", "prefix", pair)
        for suffix in EN_SUFFIXES:
            try_add(src, _compose(None, surface, suffix), "en", "suffix", pair)

    stats["existing"] = len(rows)
    stats["added"] = len(added)
    out = compact_ids(list(rows) + added)
    stats["total"] = len(out)
    stats["tr"] = sum(1 for r in out if r.get("lang") == "tr")
    stats["en"] = sum(1 for r in out if r.get("lang") == "en")
    stats["hizmet"] = sum(1 for r in out if r.get("kayit_tipi") == KAYIT_TIPI_HIZMET)
    stats["kurumsal"] = sum(1 for r in out if r.get("kayit_tipi") == "kurumsal_bilgi")
    return out, dict(stats)


def main() -> int:
    doc = json.loads(RAW.read_text(encoding="utf-8"))
    rows = list(doc.get("kayitlar") or [])
    out, stats = diversify(rows)
    print("=== DIVERSIFY ===")
    for key, value in sorted(stats.items()):
        print(f"  {key}: {value}")
    print("  kayit_tipi", dict(Counter(r.get("kayit_tipi") for r in out)))
    print("  lang", dict(Counter(r.get("lang") for r in out)))

    meta = dict(doc.get("meta") or {})
    meta["kayit_sayisi"] = len(out)
    meta["schema_version"] = "4.4.4"
    meta["diversified_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    meta["diversify_stats"] = stats
    doc["meta"] = meta
    doc["kayitlar"] = out
    payload = json.dumps(doc, ensure_ascii=False, indent=2) + "\n"
    RAW.write_text(payload, encoding="utf-8")
    PROCESSED.parent.mkdir(parents=True, exist_ok=True)
    PROCESSED.write_text(payload, encoding="utf-8")
    print(f"[OK] {RAW} n={len(out)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
