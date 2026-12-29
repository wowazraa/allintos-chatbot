"""NPZ index -> allintos.qa_embeddings backfill (primary retrieval icin)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import psycopg2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.core.config import active_paths, load_dotenv
from app.db.allintos_db import get_allintos_write_url, resolve_intent_id_for_code


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--force",
        action="store_true",
        help="Truncate qa_embeddings and re-insert from the local NPZ index.",
    )
    return parser


def main() -> int:
    args = _parser().parse_args()
    load_dotenv()
    paths = active_paths()
    if not paths["vectors"].exists() or not paths["metadata"].exists():
        print("[!] Yerel index dosyalari yok (embeddings.npz / index_meta.json).")
        print("    Ilk kurulumda: docker compose up -d --build")
        print("    chatbot-init bitene kadar bekleyin (docker compose ps -a)")
        return 1
    if not (ROOT / "data" / "processed" / "chatbot_dataset_augmented.json").is_file():
        print("[!] Augmented corpus yok. chatbot-init veya:")
        print("    docker compose run --rm chatbot-init")
        return 1
    payload = json.loads(paths["metadata"].read_text(encoding="utf-8"))
    vectors = np.load(paths["vectors"])["vectors"].astype(np.float32)
    texts = payload["texts"]
    meta = payload["meta"]

    url = get_allintos_write_url()
    if not url:
        print("[!] ALLINTOS_DB_URL missing")
        return 1
    conn = psycopg2.connect(url.replace("postgresql+psycopg2://", "postgresql://"))
    cur = conn.cursor()
    cur.execute("SELECT COUNT(*) FROM qa_embeddings")
    existing = int(cur.fetchone()[0])
    if existing and not args.force:
        print(f"qa_embeddings already has {existing} rows — skipping backfill")
        print("    Use --force to truncate and re-insert from the current NPZ index.")
        cur.close()
        conn.close()
        return 0
    if existing and args.force:
        print(f"qa_embeddings has {existing} rows — truncating (--force)")
        cur.execute("TRUNCATE TABLE qa_embeddings RESTART IDENTITY")
        conn.commit()

    inserted = 0
    skipped = 0
    for i, m in enumerate(meta):
        question = (texts[i] or "").strip()
        if not question:
            skipped += 1
            continue
        intent_code = (m.get("intent_code") or "").strip()
        intent_id = resolve_intent_id_for_code(intent_code)
        if intent_id is None:
            skipped += 1
            continue
        sektor = (m.get("beklenen_sektor") or "").strip().lower()
        answer = (m.get("cevap") or "").strip()
        if not answer:
            if intent_code in ("greeting", "thanks", "corporate_info", "ood"):
                skipped += 1
                continue
            answer = f"{sektor or 'hizmet'} sektoru icin yonlendirme kaydi."
        emb_str = "[" + ",".join(map(str, vectors[i].tolist())) + "]"
        is_augmented = bool(m.get("is_augmented")) or (m.get("zorluk", "dogrudan") not in ("dogrudan", "", None) and not str(m.get("zorluk") or "").startswith("kurumsal"))
        cur.execute(
            """
            INSERT INTO qa_embeddings (intent_id, question, answer, embedding, is_augmented, language, created_at)
            VALUES (%s, %s, %s, %s, %s, %s, CURRENT_TIMESTAMP)
            """,
            (
                intent_id,
                question,
                answer,
                emb_str,
                is_augmented,
                (m.get("lang") or "tr")[:2],
            ),
        )
        inserted += 1
        if inserted % 500 == 0:
            conn.commit()
            print(f"  ... {inserted} inserted")

    conn.commit()
    cur.execute("SELECT COUNT(*) FROM qa_embeddings")
    total = int(cur.fetchone()[0])
    cur.close()
    conn.close()
    print(f"Backfill complete: {inserted} inserted, skipped={skipped}, qa_embeddings total={total}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
