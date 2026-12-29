"""
Ham dataset temizligi + EN/TR parity raporu.

  python -m scripts.clean_dataset
  python -m scripts.clean_dataset --write   # raw JSON guncelle
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.core.config import (  # noqa: E402
    ALLOWED_PUBLIC_PATHS,
    CORPORATE_TERMS_WITHOUT_LINK,
    normalize_corporate_public_url,
)
from app.core.record_types import infer_kayit_tipi_legacy  # noqa: E402
from app.services.k0_corporate_info import sanitize_corporate_cevap  # noqa: E402
from scripts.data_augmented import _detect_lang, _max_numeric_id  # noqa: E402

RAW = ROOT / "data" / "raw" / "chatbot_dataset.json"


def _term_from_konu(konu: str) -> str | None:
    k = (konu or "").strip().lower()
    if k.startswith("kurumsal_c_"):
        return k[len("kurumsal_c_") :]
    if k.startswith("kurumsal_"):
        tail = k[len("kurumsal_") :]
        # kurumsal_e_turquality -> e_turquality
        if tail.startswith(("a_", "b_", "c_", "d_", "e_", "f_", "g_", "h_", "i_", "j_", "k_", "l_", "m_")):
            return tail[2:]
        return tail
    return None


def _normalize_kaynak_url(raw_url: str | None, *, konu: str) -> str:
    term = _term_from_konu(konu)
    return normalize_corporate_public_url(raw_url, term_key=term)


def _is_kurumsal(rec: dict) -> bool:
    konu = rec.get("konu_etiketi") or ""
    if konu.startswith("kurumsal"):
        return True
    return infer_kayit_tipi_legacy(rec) == "kurumsal_bilgi"


def audit_en_tr_parity(rows: list[dict]) -> dict:
    """TR/EN kayit dengesi — birebir ayni mi?"""
    report: dict = {}

    # Hizmet (sektor etiketli, kurumsal degil)
    hizmet_sectors = ("saglik", "turizm", "egitim", "bilisim", "eglence")
    hizmet = [
        r
        for r in rows
        if (r.get("beklenen_sektor") or "") in hizmet_sectors and not _is_kurumsal(r)
    ]
    h_tr = [r for r in hizmet if (r.get("lang") or "").startswith("tr")]
    h_en = [r for r in hizmet if (r.get("lang") or "").startswith("en")]
    h_missing = [r for r in hizmet if not (r.get("lang") or "").strip()]

    report["hizmet"] = {
        "total": len(hizmet),
        "tr": len(h_tr),
        "en": len(h_en),
        "missing_lang": len(h_missing),
        "tr_by_sector": dict(Counter(r["beklenen_sektor"] for r in h_tr)),
        "en_by_sector": dict(Counter(r["beklenen_sektor"] for r in h_en)),
        "birebir": len(h_tr) == len(h_en),
    }

    # Kurumsal — konu_etiketi bazinda TR/EN ciftleri
    by_konu: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        if _is_kurumsal(r):
            by_konu[r.get("konu_etiketi") or "?"].append(r)

    mismatches = []
    for konu, recs in sorted(by_konu.items()):
        langs = Counter(
            "tr" if (r.get("lang") or "").startswith("tr") else "en"
            if (r.get("lang") or "").startswith("en")
            else "?"
            for r in recs
        )
        tr_n = langs.get("tr", 0)
        en_n = langs.get("en", 0)
        if tr_n != en_n or langs.get("?", 0):
            mismatches.append({"konu": konu, "tr": tr_n, "en": en_n, "missing": langs.get("?", 0)})

    report["kurumsal"] = {
        "groups": len(by_konu),
        "mismatch_groups": len(mismatches),
        "birebir": len(mismatches) == 0,
        "samples": mismatches[:20],
    }

    report["metadata"] = {
        "total": len(rows),
        "with_id": sum(1 for r in rows if r.get("id") is not None),
        "without_id": sum(1 for r in rows if r.get("id") is None),
        "lang_counts": dict(Counter(r.get("lang") or "?" for r in rows)),
    }
    return report


def clean_rows(rows: list[dict], *, assign_ids: bool = True) -> tuple[list[dict], dict]:
    stats = Counter()
    next_id = _max_numeric_id(rows) + 1

    for rec in rows:
        if assign_ids and rec.get("id") is None:
            rec["id"] = next_id
            next_id += 1
            stats["id_assigned"] += 1

        if not (rec.get("lang") or "").strip():
            rec["lang"] = _detect_lang(rec.get("mesaj") or "")
            stats["lang_inferred"] += 1

        if _is_kurumsal(rec):
            konu = rec.get("konu_etiketi") or ""
            old_url = (rec.get("kaynak_url") or "").strip()
            new_url = _normalize_kaynak_url(old_url or None, konu=konu)
            if old_url != new_url:
                rec["kaynak_url"] = new_url
                stats["kaynak_url_cleaned"] += 1

            old_cevap = rec.get("cevap") or ""
            new_cevap = sanitize_corporate_cevap(old_cevap)
            if new_cevap != old_cevap:
                rec["cevap"] = new_cevap
                stats["cevap_sanitized"] += 1

    return rows, dict(stats)


def print_parity(report: dict) -> None:
    print("\n=== EN / TR PARITY ===")
    meta = report["metadata"]
    print(f"Toplam: {meta['total']} | id'li: {meta['with_id']} | idsiz: {meta['without_id']}")
    print(f"Lang: {meta['lang_counts']}")

    h = report["hizmet"]
    print(f"\nHizmet: TR={h['tr']} EN={h['en']} (lang eksik={h['missing_lang']})")
    print(f"  TR sektor: {h['tr_by_sector']}")
    print(f"  EN sektor: {h['en_by_sector']}")
    print(f"  Birebir TR=EN? {'EVET' if h['birebir'] else 'HAYIR'}")

    k = report["kurumsal"]
    print(f"\nKurumsal: {k['groups']} konu grubu, uyumsuz={k['mismatch_groups']}")
    print(f"  Birebir TR=EN (konu bazinda)? {'EVET' if k['birebir'] else 'HAYIR'}")
    if k["samples"]:
        print("  Ornek uyumsuzluklar:")
        for s in k["samples"][:10]:
            print(f"    {s['konu']}: tr={s['tr']} en={s['en']} ?= {s['missing']}")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--write", action="store_true", help="Ham JSON dosyasini guncelle")
    args = parser.parse_args()

    if not RAW.exists():
        print(f"YOK: {RAW}")
        return 1

    doc = json.loads(RAW.read_text(encoding="utf-8"))
    rows = list(doc.get("kayitlar") or [])

    parity_before = audit_en_tr_parity(rows)
    print_parity(parity_before)

    cleaned, stats = clean_rows(rows)
    print(f"\n=== TEMIZLIK ===")
    for k, v in stats.items():
        print(f"  {k}: {v}")

    parity_after = audit_en_tr_parity(cleaned)

    if args.write:
        doc["kayitlar"] = cleaned
        meta = dict(doc.get("meta") or {})
        meta["dataset_cleanup"] = {
            "stats": stats,
            "allowed_public_paths": sorted(ALLOWED_PUBLIC_PATHS),
            "terms_without_link": sorted(CORPORATE_TERMS_WITHOUT_LINK),
        }
        doc["meta"] = meta
        RAW.write_text(json.dumps(doc, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\n[OK] Yazildi: {RAW}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
