"""Seed/reset greeting and thanks QA pairs from the canonical dataset.

  python -m scripts.add_chitchat
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.core.record_types import KAYIT_TIPI_SOHBET
from app.db.database import Intent, QaEmbedding, get_db
from app.services.embedder import BGEEmbedder

RAW = ROOT / "data" / "raw" / "chatbot_dataset.json"


def add_chitchat() -> None:
    db = next(get_db())
    embedder = BGEEmbedder()

    greeting_intent = db.query(Intent).filter_by(intent_code="greeting").first()
    thanks_intent = db.query(Intent).filter_by(intent_code="thanks").first()
    if greeting_intent is None or thanks_intent is None:
        raise SystemExit("greeting/thanks intent rows are missing — run database bootstrap.")

    payload = json.loads(RAW.read_text(encoding="utf-8"))
    rows = [
        rec
        for rec in payload.get("kayitlar") or []
        if rec.get("kayit_tipi") == KAYIT_TIPI_SOHBET
    ]
    if not rows:
        raise SystemExit(f"No sohbet rows in {RAW}")

    db.query(QaEmbedding).filter(
        QaEmbedding.intent_id.in_([greeting_intent.id, thanks_intent.id])
    ).delete(synchronize_session=False)
    db.commit()

    intent_by_code = {"greeting": greeting_intent.id, "thanks": thanks_intent.id}
    for rec in rows:
        code = rec.get("intent_code") or "greeting"
        if code == "identity":
            code = "greeting"
        intent_id = intent_by_code.get(code)
        if intent_id is None:
            continue
        question = (rec.get("mesaj") or "").strip()
        answer = (rec.get("cevap") or "").strip()
        if not question or not answer:
            continue
        vec = embedder.encode_dense([question])[0].tolist()
        db.add(
            QaEmbedding(
                question=question,
                answer=answer,
                embedding=vec,
                intent_id=intent_id,
                is_augmented=bool(rec.get("is_augmented")),
            )
        )
    db.commit()
    print(f"Chitchat QAs synced from dataset ({len(rows)} sohbet rows).")


if __name__ == "__main__":
    add_chitchat()
