"""Prune redundant service intent augmentations while strictly preserving corporate, greeting, thanks, and OOD records.

Usage:
    python -m scripts.prune_service_intents
"""

from __future__ import annotations

import json
import shutil
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "chatbot_dataset.json"
BACKUP = ROOT / "data" / "raw" / "chatbot_dataset.backup_before_prune.json"


def is_protected(rec: dict) -> bool:
    """Check if record belongs to strictly protected categories."""
    return (
        rec.get("kayit_tipi") in ["kurumsal_bilgi", "kurumsal", "sohbet", "fallback", "qa"]
        or rec.get("intent_code") in ["corporate_info", "greeting", "thanks", "ood"]
        or rec.get("konu_etiketi") in ["greeting", "thanks", "identity", "ood"]
    )


def main() -> int:
    if not RAW.is_file():
        print(f"[!] File not found: {RAW}")
        return 1

    print(f"[*] Reading {RAW}...")
    with RAW.open(encoding="utf-8") as f:
        doc = json.load(f)

    original_records = doc.get("kayitlar", [])
    total_orig = len(original_records)
    print(f"[*] Total original records: {total_orig}")

    # 1. Separate protected records
    protected = [r for r in original_records if is_protected(r)]
    print(f"[+] Protected records (corporate, greeting, thanks, ood, sohbet): {len(protected)}")

    # Verify counts
    prot_intents = Counter(r.get("intent_code") for r in protected)
    print("    Protected intents breakdown:", dict(prot_intents))

    # 2. Extract non-augmented service records
    hizmet_candidates = [
        r for r in original_records 
        if not is_protected(r) and not r.get("is_augmented")
    ]
    print(f"[*] Non-augmented service records: {len(hizmet_candidates)}")

    # 3. Deduplicate concept variations (max 1 variation per concept root)
    concept_counts: dict[tuple, int] = defaultdict(int)
    filtered_hizmet = []
    for r in hizmet_candidates:
        msg = (r.get("normalize_mesaj") or r.get("mesaj") or "").strip().lower()
        # Key concept based on intent, language, and first 30 normalized characters
        concept_key = (r.get("intent_code"), r.get("lang"), msg[:30])
        if concept_counts[concept_key] < 1:
            concept_counts[concept_key] += 1
            filtered_hizmet.append(r)

    print(f"[+] Filtered unique service records: {len(filtered_hizmet)}")
    hizmet_breakdown = Counter((r.get("intent_code"), r.get("lang")) for r in filtered_hizmet)
    print("    Hizmet breakdown:", dict(hizmet_breakdown))

    # 4. Combine and re-index IDs sequentially
    combined = protected + filtered_hizmet
    for i, r in enumerate(combined, start=1):
        r["id"] = i

    print(f"[+] Total pruned dataset records: {len(combined)}")

    # 5. Create backup before writing
    print(f"[*] Creating backup at {BACKUP}...")
    shutil.copy2(RAW, BACKUP)

    # 6. Update metadata
    meta = dict(doc.get("meta") or {})
    meta["kayit_sayisi"] = len(combined)
    meta["total_kayit"] = len(combined)
    meta["pruned_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    meta["prune_stats"] = {
        "original_total": total_orig,
        "pruned_total": len(combined),
        "reduction_pct": round((1 - (len(combined) / total_orig)) * 100, 2),
        "protected_kept": len(protected),
        "hizmet_kept": len(filtered_hizmet),
        "protected_breakdown": dict(prot_intents),
        "hizmet_breakdown": {f"{k[0]}_{k[1]}": v for k, v in hizmet_breakdown.items()},
    }

    doc["meta"] = meta
    doc["kayitlar"] = combined

    payload = json.dumps(doc, ensure_ascii=False, indent=2) + "\n"
    RAW.write_text(payload, encoding="utf-8")
    print(f"[SUCCESS] Wrote {len(combined)} records to {RAW}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
