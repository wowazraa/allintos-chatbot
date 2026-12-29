"""Fix hizmet answers in Allintos Postgres with UTF-8."""

from __future__ import annotations

import sys
from pathlib import Path

import psycopg2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.core.config import load_dotenv
from app.core.dataset_quality import hizmet_cevap
from app.db.allintos_db import get_allintos_write_url

INTENT_SECTOR = {
    "health_appointment": "saglik",
    "tourism_hotel": "turizm",
    "education_enrollment": "egitim",
    "bilisim_integration": "bilisim",
    "eglence_streaming": "eglence",
}


def main() -> int:
    load_dotenv()
    url = get_allintos_write_url()
    if not url:
        print("[!] ALLINTOS_DB_URL missing")
        return 1
    conn = psycopg2.connect(url.replace("postgresql+psycopg2://", "postgresql://"))
    cur = conn.cursor()
    total = 0
    for code, sector in INTENT_SECTOR.items():
        for lang in ("tr", "en"):
            answer = hizmet_cevap(sector, lang)
            cur.execute(
                """
                UPDATE qa_embeddings q
                SET answer = %s
                FROM intents i
                WHERE q.intent_id = i.id
                  AND i.intent_code = %s
                  AND q.language = %s
                """,
                (answer, code, lang),
            )
            total += cur.rowcount
    conn.commit()
    cur.execute(
        """
        SELECT q.answer FROM qa_embeddings q
        JOIN intents i ON i.id = q.intent_id
        WHERE i.intent_code = 'health_appointment' AND q.language = 'tr'
        LIMIT 1
        """
    )
    row = cur.fetchone()
    cur.close()
    conn.close()
    print(f"updated={total} sample={row[0] if row else ''}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
