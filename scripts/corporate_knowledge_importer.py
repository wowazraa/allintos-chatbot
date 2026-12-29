"""Dependency-light corporate K0 corpus transformation and database sync."""

from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol, Sequence

from psycopg2.extras import Json, execute_values

from app.core.corporate_knowledge_manifest import CORPORATE_CORPUS


class CorporateKnowledgeImportError(RuntimeError):
    """Raised when the canonical source cannot be imported safely."""


@dataclass(frozen=True)
class CorporateKnowledgeDocument:
    document_code: str
    title: str
    content: str
    content_type: str
    source_name: str
    source_url: str | None
    metadata: dict[str, Any]
    language_code: str
    is_active: bool = True

    def comparable(self) -> tuple[Any, ...]:
        return (
            self.title,
            self.content,
            self.content_type,
            self.source_name,
            self.source_url,
            self.metadata,
            self.language_code,
            self.is_active,
        )


@dataclass(frozen=True)
class ImportReport:
    inserted: int
    updated: int
    unchanged: int
    documents: int
    query_variants: int
    topics: int

    @property
    def changes(self) -> int:
        return self.inserted + self.updated

    def as_dict(self) -> dict[str, int]:
        return {
            "inserted": self.inserted,
            "updated": self.updated,
            "unchanged": self.unchanged,
            "documents": self.documents,
            "query_variants": self.query_variants,
            "topics": self.topics,
            "changes": self.changes,
        }


class KnowledgeDocumentStore(Protocol):
    def fetch_existing(
        self, document_codes: Sequence[str]
    ) -> dict[str, CorporateKnowledgeDocument]: ...

    def upsert(self, documents: Sequence[CorporateKnowledgeDocument]) -> None: ...


def canonical_source_path(root: Path) -> Path:
    return root / CORPORATE_CORPUS.source_relative_path


def stable_document_code(topic: str, language_code: str) -> str:
    """Build a readable stable key from the document's semantic identity."""
    normalized_topic = unicodedata.normalize("NFKD", topic).encode("ascii", "ignore").decode()
    slug = re.sub(r"[^a-z0-9]+", "-", normalized_topic.lower()).strip("-")
    if not slug:
        slug = "topic"
    digest = hashlib.sha256(f"{language_code}\0{topic}".encode("utf-8")).hexdigest()[:12]
    return f"corp-{language_code}-{slug[:100]}-{digest}"


def _required_text(record: dict[str, Any], field: str, index: int) -> str:
    value = record.get(field)
    if not isinstance(value, str) or not value.strip():
        raise CorporateKnowledgeImportError(
            f"Corporate record at index {index} has an empty or invalid {field!r}."
        )
    return value.strip()


def _required_record_id(record: dict[str, Any], index: int) -> int:
    value = record.get("id")
    if isinstance(value, bool) or not isinstance(value, int):
        raise CorporateKnowledgeImportError(
            f"Corporate record at index {index} has an invalid 'id'."
        )
    return value


def load_canonical_payload(source_path: Path) -> dict[str, Any]:
    if not source_path.is_file():
        raise CorporateKnowledgeImportError(
            f"Canonical corporate source is missing: {source_path}"
        )
    try:
        payload = json.loads(source_path.read_text(encoding="utf-8"))
    except UnicodeDecodeError as exc:
        raise CorporateKnowledgeImportError(
            f"Canonical corporate source is not valid UTF-8: {source_path}"
        ) from exc
    except json.JSONDecodeError as exc:
        raise CorporateKnowledgeImportError(
            f"Canonical corporate source contains invalid JSON at "
            f"line {exc.lineno}, column {exc.colno}: {source_path}"
        ) from exc
    if not isinstance(payload, dict) or not isinstance(payload.get("kayitlar"), list):
        raise CorporateKnowledgeImportError(
            "Canonical corporate source must be an object with a 'kayitlar' list."
        )
    return payload


def build_canonical_documents(
    payload: dict[str, Any],
) -> list[CorporateKnowledgeDocument]:
    records = payload.get("kayitlar")
    if not isinstance(records, list):
        raise CorporateKnowledgeImportError("Source payload has no valid 'kayitlar' list.")

    corporate: list[dict[str, Any]] = []
    source_indexes: list[int] = []
    for index, record in enumerate(records):
        if not isinstance(record, dict):
            raise CorporateKnowledgeImportError(f"Record at index {index} is not an object.")
        if record.get("kayit_tipi") == CORPORATE_CORPUS.record_type:
            corporate.append(record)
            source_indexes.append(index)

    if len(corporate) != CORPORATE_CORPUS.expected_query_variants:
        raise CorporateKnowledgeImportError(
            "Corporate query variant invariant failed: "
            f"found {len(corporate)}, expected {CORPORATE_CORPUS.expected_query_variants}."
        )

    grouped: dict[tuple[str, str], list[dict[str, Any]]] = {}
    seen_ids: set[int] = set()
    for record, index in zip(corporate, source_indexes):
        record_id = _required_record_id(record, index)
        if record_id in seen_ids:
            raise CorporateKnowledgeImportError(
                f"Duplicate corporate record id {record_id} at index {index}."
            )
        seen_ids.add(record_id)

        language = _required_text(record, "lang", index).lower()
        if language not in CORPORATE_CORPUS.expected_languages:
            raise CorporateKnowledgeImportError(
                f"Corporate record {record_id} has unsupported language {language!r}."
            )
        topic = _required_text(record, "konu_etiketi", index)
        _required_text(record, "mesaj", index)
        _required_text(record, "normalize_mesaj", index)
        _required_text(record, "cevap", index)
        _required_text(record, "zorluk", index)
        mode = _required_text(record, "beklenen_mod", index)
        if mode != "BILGI":
            raise CorporateKnowledgeImportError(
                f"Corporate record {record_id} has unexpected beklenen_mod {mode!r}."
            )
        grouped.setdefault((topic, language), []).append(record)

    topics = {topic for topic, _language in grouped}
    if len(topics) != CORPORATE_CORPUS.expected_topics:
        raise CorporateKnowledgeImportError(
            f"Corporate topic invariant failed: found {len(topics)}, "
            f"expected {CORPORATE_CORPUS.expected_topics}."
        )

    expected_languages = set(CORPORATE_CORPUS.expected_languages)
    parity_errors = {
        topic: sorted({language for grouped_topic, language in grouped if grouped_topic == topic})
        for topic in topics
        if {language for grouped_topic, language in grouped if grouped_topic == topic}
        != expected_languages
    }
    if parity_errors:
        preview = list(sorted(parity_errors.items()))[:5]
        raise CorporateKnowledgeImportError(
            f"Corporate TR/EN topic parity invariant failed; examples: {preview}."
        )

    documents: list[CorporateKnowledgeDocument] = []
    for (topic, language), group_records in sorted(grouped.items()):
        contents = {str(record["cevap"]).strip() for record in group_records}
        if len(contents) != 1:
            raise CorporateKnowledgeImportError(
                f"Topic {topic!r} language {language!r} has {len(contents)} canonical answers."
            )
        content = next(iter(contents))
        if not content:
            raise CorporateKnowledgeImportError(
                f"Topic {topic!r} language {language!r} has empty content."
            )

        source_urls = {
            str(record.get("kaynak_url") or "").strip() for record in group_records
        }
        if len(source_urls) != 1:
            raise CorporateKnowledgeImportError(
                f"Topic {topic!r} language {language!r} has conflicting source URLs."
            )
        source_url = next(iter(source_urls)) or None

        categories = {str(record["zorluk"]).strip() for record in group_records}
        if len(categories) != 1:
            raise CorporateKnowledgeImportError(
                f"Topic {topic!r} language {language!r} has conflicting categories."
            )
        category = next(iter(categories))

        query_rows = sorted(
            (
                str(record["normalize_mesaj"]).strip(),
                str(record["mesaj"]).strip(),
                int(record["id"]),
            )
            for record in group_records
        )
        normalized_queries = [row[0] for row in query_rows]
        if len(normalized_queries) != len(set(normalized_queries)):
            raise CorporateKnowledgeImportError(
                f"Topic {topic!r} language {language!r} has duplicate normalized queries."
            )
        queries = [row[1] for row in query_rows]
        record_ids = [row[2] for row in query_rows]
        if not queries:
            raise CorporateKnowledgeImportError(
                f"Topic {topic!r} language {language!r} has no queries."
            )

        documents.append(
            CorporateKnowledgeDocument(
                document_code=stable_document_code(topic, language),
                title=queries[0],
                content=content,
                content_type=CORPORATE_CORPUS.content_type,
                source_name="chatbot_dataset.json",
                source_url=source_url,
                metadata={
                    "corpus_id": CORPORATE_CORPUS.corpus_id,
                    "konu_etiketi": topic,
                    "category": category,
                    "zorluk": category,
                    "beklenen_mod": "BILGI",
                    "queries": queries,
                    "normalize_queries": normalized_queries,
                    "chatbot_record_ids": record_ids,
                    "source_record_count": len(query_rows),
                },
                language_code=language,
            )
        )

    document_codes = [document.document_code for document in documents]
    if len(documents) != CORPORATE_CORPUS.expected_documents:
        raise CorporateKnowledgeImportError(
            f"Corporate document invariant failed: found {len(documents)}, "
            f"expected {CORPORATE_CORPUS.expected_documents}."
        )
    if len(document_codes) != len(set(document_codes)):
        raise CorporateKnowledgeImportError("Duplicate canonical document codes generated.")
    if len({(document.content, document.language_code) for document in documents}) != len(
        documents
    ):
        raise CorporateKnowledgeImportError(
            "Canonical answer/language pairs are not unique across documents."
        )
    if sum(len(document.metadata["queries"]) for document in documents) != len(corporate):
        raise CorporateKnowledgeImportError(
            "Corporate query aggregation invariant failed after document grouping."
        )
    return documents


class PsycopgKnowledgeDocumentStore:
    def __init__(self, connection: Any) -> None:
        self.connection = connection

    def fetch_existing(
        self, document_codes: Sequence[str]
    ) -> dict[str, CorporateKnowledgeDocument]:
        if not document_codes:
            return {}
        with self.connection.cursor() as cursor:
            cursor.execute(
                """
                SELECT document_code, title, content, content_type, source_name,
                       source_url, metadata, language_code, is_active
                FROM knowledge_documents
                WHERE document_code = ANY(%s)
                """,
                (list(document_codes),),
            )
            rows = cursor.fetchall()
        existing: dict[str, CorporateKnowledgeDocument] = {}
        for row in rows:
            metadata = row[6]
            if isinstance(metadata, str):
                metadata = json.loads(metadata)
            existing[str(row[0])] = CorporateKnowledgeDocument(
                document_code=str(row[0]),
                title=str(row[1]),
                content=str(row[2]),
                content_type=str(row[3]),
                source_name=str(row[4]),
                source_url=row[5],
                metadata=metadata,
                language_code=str(row[7]),
                is_active=bool(row[8]),
            )
        return existing

    def upsert(self, documents: Sequence[CorporateKnowledgeDocument]) -> None:
        if not documents:
            return
        values = [
            (
                document.document_code,
                document.title,
                document.content,
                document.content_type,
                document.source_name,
                document.source_url,
                Json(document.metadata),
                document.language_code,
                document.is_active,
            )
            for document in documents
        ]
        with self.connection.cursor() as cursor:
            execute_values(
                cursor,
                """
                INSERT INTO knowledge_documents
                  (document_code, title, content, content_type, source_name,
                   source_url, metadata, language_code, is_active)
                VALUES %s
                ON CONFLICT (document_code) DO UPDATE SET
                  title = EXCLUDED.title,
                  content = EXCLUDED.content,
                  content_type = EXCLUDED.content_type,
                  source_name = EXCLUDED.source_name,
                  source_url = EXCLUDED.source_url,
                  metadata = EXCLUDED.metadata,
                  language_code = EXCLUDED.language_code,
                  is_active = EXCLUDED.is_active,
                  updated_at = CURRENT_TIMESTAMP
                """,
                values,
                page_size=len(values),
            )


def synchronize_documents(
    store: KnowledgeDocumentStore,
    documents: Sequence[CorporateKnowledgeDocument],
) -> ImportReport:
    existing = store.fetch_existing([document.document_code for document in documents])
    inserted: list[CorporateKnowledgeDocument] = []
    updated: list[CorporateKnowledgeDocument] = []
    unchanged = 0
    for document in documents:
        current = existing.get(document.document_code)
        if current is None:
            inserted.append(document)
        elif current.comparable() != document.comparable():
            updated.append(document)
        else:
            unchanged += 1
    store.upsert([*inserted, *updated])
    return ImportReport(
        inserted=len(inserted),
        updated=len(updated),
        unchanged=unchanged,
        documents=len(documents),
        query_variants=sum(len(document.metadata["queries"]) for document in documents),
        topics=len({str(document.metadata["konu_etiketi"]) for document in documents}),
    )


def import_canonical_corpus(connection: Any, source_path: Path) -> ImportReport:
    """Validate the entire source first, then synchronize using the caller's transaction."""
    payload = load_canonical_payload(source_path)
    documents = build_canonical_documents(payload)
    return synchronize_documents(PsycopgKnowledgeDocumentStore(connection), documents)


__all__ = [
    "CorporateKnowledgeDocument",
    "CorporateKnowledgeImportError",
    "ImportReport",
    "PsycopgKnowledgeDocumentStore",
    "build_canonical_documents",
    "canonical_source_path",
    "import_canonical_corpus",
    "load_canonical_payload",
    "stable_document_code",
    "synchronize_documents",
]
