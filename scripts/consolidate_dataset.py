"""
Tek kaynak dataset: sohbet + kurumsal + hizmet + OOD, kanonik şema.

  python -m scripts.consolidate_dataset
  python -m scripts.consolidate_dataset --write
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.core.dataset_quality import OOD_CEVAP, sohbet_cevap  # noqa: E402
from app.core.corporate_knowledge_manifest import CORPORATE_CORPUS  # noqa: E402
from app.core.dataset_schema import (  # noqa: E402
    canonical_record,
    compact_ids,
    normalize_text,
    should_drop_record,
)
from app.core.record_types import (  # noqa: E402
    KAYIT_TIPI_FALLBACK,
    KAYIT_TIPI_KURUMSAL,
    KAYIT_TIPI_SOHBET,
)

RAW = ROOT / "data" / "raw" / "chatbot_dataset.json"

GREETING_TR = (
    "Merhaba",
    "Merhabalar",
    "Selam",
    "Selamlar",
    "Selamun aleykum",
    "Selamın aleyküm",
    "Selamün aleyküm",
    "Aleyküm selam",
    "Aleykum selam",
    "Sa",
    "As",
    "Sea",
    "Ase",
    "Günaydın",
    "İyi akşamlar",
    "İyi geceler",
    "İyi günler",
    "Hey",
    "Mrb",
    "Slm",
    "Naber",
    "Kolay gelsin",
)
GREETING_EN = (
    "Hello",
    "Hi",
    "Hey",
    "Hi there",
    "Hello there",
    "Good morning",
    "Good evening",
    "Greetings",
)
THANKS_TR = (
    "Teşekkür ederim",
    "Teşekkürler",
    "Çok teşekkür ederim",
    "Sağ ol",
    "Sağ olun",
    "Eyvallah",
    "Görüşmek üzere",
    "Hoşça kal",
    "Hoşça kalın",
    "Kendine iyi bak",
    "İyi çalışmalar",
    "Rica ederim",
    "Ne demek",
    "Önemli değil",
    "Görüşürüz",
    "Bay bay",
)
THANKS_EN = (
    "Thank you",
    "Thanks",
    "Thank you so much",
    "Ty",
    "Thx",
    "Bye",
    "Goodbye",
    "See you",
)
IDENTITY_TR = (
    "Nasılsın",
    "Nasılsınız",
    "Kimsiniz",
    "Kimsin",
    "Kimsin sen",
    "Nesin sen",
    "Bot musun",
    "Yapay zeka mısın",
    "Ne yapıyorsun",
    "Adın ne",
)
IDENTITY_EN = (
    "Who are you",
    "What are you",
    "Are you human",
    "Are you a robot",
    "Are you AI",
    "How are you",
)
OOD_TR = (
    "Bugün hava nasıl",
    "Hava durumu İstanbul",
    "Maç skoru ne oldu",
    "Yemek tarifi ver",
    "Bitcoin fiyatı nedir",
    "Bana bir şaka anlat",
    "Python kodu yazar mısın",
    "Sevgilimle tartıştık ne yapayım",
    "Hangi hisse senedini alayım",
    "En yakın restoran nerede",
    "Saç kesimi önerisi",
    "Futbol bahis oranı",
)
OOD_EN = (
    "What's the weather today",
    "Tell me a joke",
    "What is the Bitcoin price",
    "Write a Python script for me",
    "Who won the football match",
    "Give me a pasta recipe",
    "Which stock should I buy",
    "Where is the nearest restaurant",
    "Help me with my relationship",
    "What time is it in Tokyo",
)


def _seed_row(
    *,
    kayit_tipi: str,
    intent_code: str,
    lang: str,
    mesaj: str,
    cevap: str,
    konu: str,
    mod: str,
) -> dict:
    msg = normalize_text(mesaj)
    return {
        "kayit_tipi": kayit_tipi,
        "intent_code": intent_code,
        "lang": lang,
        "mesaj": msg,
        "normalize_mesaj": msg.lower(),
        "beklenen_sektor": "ood" if kayit_tipi == KAYIT_TIPI_FALLBACK else "",
        "beklenen_mod": mod,
        "konu_etiketi": konu,
        "cevap": cevap,
        "kaynak_url": "",
        "zorluk": "dogrudan",
        "varyant": "duz",
        "is_augmented": False,
        "source_pair_tr_id": None,
    }


def extra_gold_rows() -> list[dict]:
    rows: list[dict] = []
    for msg in GREETING_TR:
        rows.append(_seed_row(kayit_tipi=KAYIT_TIPI_SOHBET, intent_code="greeting", lang="tr", mesaj=msg, cevap=sohbet_cevap(msg, "tr", "greeting"), konu="greeting", mod="SOHBET"))
    for msg in GREETING_EN:
        rows.append(_seed_row(kayit_tipi=KAYIT_TIPI_SOHBET, intent_code="greeting", lang="en", mesaj=msg, cevap=sohbet_cevap(msg, "en", "greeting"), konu="greeting", mod="SOHBET"))
    for msg in THANKS_TR:
        rows.append(_seed_row(kayit_tipi=KAYIT_TIPI_SOHBET, intent_code="thanks", lang="tr", mesaj=msg, cevap=sohbet_cevap(msg, "tr", "thanks"), konu="thanks", mod="SOHBET"))
    for msg in THANKS_EN:
        rows.append(_seed_row(kayit_tipi=KAYIT_TIPI_SOHBET, intent_code="thanks", lang="en", mesaj=msg, cevap=sohbet_cevap(msg, "en", "thanks"), konu="thanks", mod="SOHBET"))
    for msg in IDENTITY_TR:
        rows.append(_seed_row(kayit_tipi=KAYIT_TIPI_SOHBET, intent_code="greeting", lang="tr", mesaj=msg, cevap=sohbet_cevap(msg, "tr", "identity"), konu="identity", mod="SOHBET"))
    for msg in IDENTITY_EN:
        rows.append(_seed_row(kayit_tipi=KAYIT_TIPI_SOHBET, intent_code="greeting", lang="en", mesaj=msg, cevap=sohbet_cevap(msg, "en", "identity"), konu="identity", mod="SOHBET"))
    for msg in OOD_TR:
        rows.append(_seed_row(kayit_tipi=KAYIT_TIPI_FALLBACK, intent_code="ood", lang="tr", mesaj=msg, cevap=OOD_CEVAP["tr"], konu="ood", mod="FB"))
    for msg in OOD_EN:
        rows.append(_seed_row(kayit_tipi=KAYIT_TIPI_FALLBACK, intent_code="ood", lang="en", mesaj=msg, cevap=OOD_CEVAP["en"], konu="ood", mod="FB"))
    return rows


def consolidate(rows: list[dict]) -> tuple[list[dict], dict]:
    stats: Counter[str] = Counter()
    seen_msg: set[tuple[str, str]] = set()
    out: list[dict] = []

    for rec in rows:
        if should_drop_record(rec):
            stats["dropped_suffix_clone"] += 1
            continue
        canon = canonical_record(rec)
        key = (canon["lang"], canon["normalize_mesaj"])
        if key in seen_msg:
            stats["dropped_duplicate_message"] += 1
            continue
        seen_msg.add(key)
        out.append(canon)

    for rec in extra_gold_rows():
        canon = canonical_record(rec, keep_id=False)
        key = (canon["lang"], canon["normalize_mesaj"])
        if key in seen_msg:
            stats["seed_already_present"] += 1
            continue
        seen_msg.add(key)
        out.append(canon)
        stats["seed_added"] += 1

    out = compact_ids(out)
    stats["total"] = len(out)
    stats["sohbet"] = sum(1 for r in out if r["kayit_tipi"] == KAYIT_TIPI_SOHBET)
    stats["kurumsal"] = sum(1 for r in out if r["kayit_tipi"] == KAYIT_TIPI_KURUMSAL)
    stats["fallback"] = sum(1 for r in out if r["kayit_tipi"] == KAYIT_TIPI_FALLBACK)
    stats["missing_intent"] = sum(1 for r in out if not r.get("intent_code"))
    stats["missing_kayit_tipi"] = sum(1 for r in out if not r.get("kayit_tipi"))
    stats["localhost_url"] = sum(1 for r in out if "localhost" in (r.get("kaynak_url") or ""))
    return out, dict(stats)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()

    doc = json.loads(RAW.read_text(encoding="utf-8"))
    rows = list(doc.get("kayitlar") or [])
    cleaned, stats = consolidate(rows)

    print("=== CONSOLIDATE ===")
    for key, value in stats.items():
        print(f"  {key}: {value}")
    print("  kayit_tipi", dict(Counter(r["kayit_tipi"] for r in cleaned)))
    print("  intent", dict(Counter(r["intent_code"] for r in cleaned)))
    print("  lang", dict(Counter(r["lang"] for r in cleaned)))

    corp = [r for r in cleaned if r["kayit_tipi"] == KAYIT_TIPI_KURUMSAL]
    topics = {r["konu_etiketi"] for r in corp}
    print(f"  kurumsal variants={len(corp)} topics={len(topics)} expected_variants={CORPORATE_CORPUS.expected_query_variants}")

    if stats.get("missing_intent") or stats.get("missing_kayit_tipi") or stats.get("localhost_url"):
        print("[!] Şema hâlâ eksik alan içeriyor.")
        return 1

    if not args.write:
        print("Dry-run. Yazmak için --write")
        return 0

    meta = dict(doc.get("meta") or {})
    meta["kayit_sayisi"] = len(cleaned)
    meta["schema_version"] = "4.4"
    meta["consolidated_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    meta["format"] = ",".join(
        [
            "id",
            "kayit_tipi",
            "intent_code",
            "lang",
            "mesaj",
            "normalize_mesaj",
            "beklenen_sektor",
            "beklenen_mod",
            "konu_etiketi",
            "cevap",
            "kaynak_url",
            "zorluk",
            "varyant",
            "is_augmented",
            "source_pair_tr_id",
        ]
    )
    meta["consolidate_stats"] = stats
    doc["meta"] = meta
    doc["kayitlar"] = cleaned
    RAW.write_text(json.dumps(doc, ensure_ascii=False, indent=2), encoding="utf-8")
    processed = ROOT / "data" / "processed" / "chatbot_dataset_augmented.json"
    processed.parent.mkdir(parents=True, exist_ok=True)
    processed.write_text(json.dumps(doc, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[OK] Yazildi: {RAW}")
    print(f"[OK] Yazildi: {processed}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
