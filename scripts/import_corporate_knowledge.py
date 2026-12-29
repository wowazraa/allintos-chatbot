"""Import the tracked canonical corporate K0 corpus into Allintos PostgreSQL."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.core.config import load_dotenv
from app.db.allintos_db import connect_allintos_write
from scripts.corporate_knowledge_importer import (
    CorporateKnowledgeImportError,
    PsycopgKnowledgeDocumentStore,
    build_canonical_documents,
    canonical_source_path,
    load_canonical_payload,
    synchronize_documents,
)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate and transform the canonical source without connecting to PostgreSQL.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    source_path = canonical_source_path(ROOT)
    try:
        payload = load_canonical_payload(source_path)
        documents = build_canonical_documents(payload)
        if args.dry_run:
            report = {
                "status": "validated",
                "documents": len(documents),
                "query_variants": sum(
                    len(document.metadata["queries"]) for document in documents
                ),
                "topics": len(
                    {document.metadata["konu_etiketi"] for document in documents}
                ),
            }
        else:
            load_dotenv()
            connection = connect_allintos_write()
            try:
                with connection:
                    import_report = synchronize_documents(
                        PsycopgKnowledgeDocumentStore(connection), documents
                    )
                report = {"status": "synchronized", **import_report.as_dict()}
            finally:
                connection.close()
    except CorporateKnowledgeImportError as exc:
        print(f"Corporate knowledge import failed: {exc}", file=sys.stderr)
        return 1
    except Exception as exc:
        print(
            f"Corporate knowledge import failed; transaction was rolled back: {exc}",
            file=sys.stderr,
        )
        return 1

    print(json.dumps(report, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
