"""Canonical corporate K0 corpus identity and validation expectations."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class CorporateCorpusManifest:
    corpus_id: str
    source_relative_path: str
    record_type: str
    content_type: str
    expected_query_variants: int
    expected_documents: int
    expected_topics: int
    expected_languages: tuple[str, ...]

    def __post_init__(self) -> None:
        if self.expected_documents != self.expected_topics * len(
            self.expected_languages
        ):
            raise ValueError(
                "Corporate corpus manifest document/topic/language counts disagree."
            )
        if len(self.expected_languages) != len(set(self.expected_languages)):
            raise ValueError("Corporate corpus manifest languages must be unique.")


CORPORATE_CORPUS = CorporateCorpusManifest(
    corpus_id="chatbot-corporate-k0-v1",
    source_relative_path="data/raw/chatbot_dataset.json",
    record_type="kurumsal_bilgi",
    content_type="corporate",
    expected_query_variants=466,
    expected_documents=190,
    expected_topics=95,
    expected_languages=("tr", "en"),
)


__all__ = ["CORPORATE_CORPUS", "CorporateCorpusManifest"]
