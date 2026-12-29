"""Canonical chatbot dataset record shape (single source of truth)."""

from __future__ import annotations

import re
from typing import Any
from urllib.parse import urlsplit

from app.core.dataset_quality import repair_oem_mojibake
from app.core.intent_mapping import resolve_intent, resolve_intent_from_record
from app.core.record_types import (
    KAYIT_TIPI_FALLBACK,
    KAYIT_TIPI_HIZMET,
    KAYIT_TIPI_KURUMSAL,
    KAYIT_TIPI_SOHBET,
    infer_kayit_tipi_legacy,
)

CANONICAL_FIELDS: tuple[str, ...] = (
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
)

_WS = re.compile(r"\s+")
_DEFENSE = re.compile(
    r"\b(askeri|savunma\s+sanayi|savunma\s+bakanl[iı]|military|nato)\b",
    re.I,
)
_INTERNAL_HOSTS = frozenset({"localhost", "127.0.0.1", "web", "0.0.0.0"})

# Mechanical suffix clones of a single OTT seed (ids from the 300126 family).
DROP_SOURCE_IDS = frozenset({300127, 300128, 300129, 300130})


def normalize_text(text: str | None) -> str:
    return _WS.sub(" ", (text or "").strip())


def normalize_lang(value: str | None) -> str:
    raw = (value or "tr").strip().lower()
    if raw.startswith("en"):
        return "en"
    return "tr"


def kaynak_url_to_path(url: str | None) -> str:
    raw = (url or "").strip()
    if not raw:
        return ""
    parsed = urlsplit(raw)
    host = (parsed.hostname or "").lower()
    if parsed.scheme in ("http", "https") and host in _INTERNAL_HOSTS:
        path = parsed.path or "/"
        return path if path.startswith("/") else f"/{path}"
    if raw.startswith(("http://localhost", "https://localhost", "http://127.0.0.1", "http://web:")):
        path = parsed.path or "/"
        return path if path.startswith("/") else f"/{path}"
    if parsed.scheme in ("http", "https"):
        return raw
    if not raw.startswith("/"):
        return f"/{raw}"
    return raw


def is_defense_ood(text: str) -> bool:
    return bool(_DEFENSE.search(text or ""))


def should_drop_record(rec: dict[str, Any]) -> bool:
    rid = rec.get("id")
    if isinstance(rid, int) and rid in DROP_SOURCE_IDS:
        return True
    varyant = (rec.get("varyant") or "").strip().lower()
    if varyant == "suffix" and rec.get("kaynak_kok"):
        return True
    return False


def canonical_record(rec: dict[str, Any], *, keep_id: bool = True) -> dict[str, Any]:
    mesaj = normalize_text(repair_oem_mojibake(rec.get("mesaj") or rec.get("ham_mesaj") or ""))
    lang = normalize_lang(rec.get("lang"))
    kayit_tipi = rec.get("kayit_tipi") or infer_kayit_tipi_legacy(rec)

    if is_defense_ood(mesaj) and kayit_tipi == KAYIT_TIPI_HIZMET:
        kayit_tipi = KAYIT_TIPI_FALLBACK

    if kayit_tipi == KAYIT_TIPI_SOHBET:
        intent = (rec.get("intent_code") or "greeting").strip().lower()
        if intent == "identity":
            intent = "greeting"
            konu = rec.get("konu_etiketi") or "identity"
        else:
            konu = rec.get("konu_etiketi") or intent
        if intent not in ("greeting", "thanks"):
            intent = "greeting"
        sektor = ""
        mod = "SOHBET"
        zorluk = rec.get("zorluk") or "dogrudan"
    elif kayit_tipi == KAYIT_TIPI_KURUMSAL:
        intent = "corporate_info"
        konu = rec.get("konu_etiketi") or ""
        sektor = ""
        mod = "BILGI"
        zorluk = rec.get("zorluk") or konu or "dogrudan"
    elif kayit_tipi == KAYIT_TIPI_FALLBACK:
        intent = "ood"
        konu = rec.get("konu_etiketi") or "ood"
        sektor = "ood"
        mod = "FB"
        zorluk = rec.get("zorluk") or "belirsiz"
    else:
        kayit_tipi = KAYIT_TIPI_HIZMET
        sektor = (rec.get("beklenen_sektor") or rec.get("beklened_sektor") or "").strip().lower()
        if sektor in ("belirsiz", "kurumsal"):
            sektor = "ood" if sektor == "belirsiz" else ""
        mod = (rec.get("beklenen_mod") or rec.get("beklened_mod") or "K1").strip().upper()
        if mod not in ("K1", "K2"):
            mod = "K1"
        intent = rec.get("intent_code") or resolve_intent(sektor)
        konu = rec.get("konu_etiketi") or ""
        zorluk = rec.get("zorluk") or "dogrudan"

    varyant = (rec.get("varyant") or "duz").strip() or "duz"
    varyant_l = varyant.lower()
    # Prefix/suffix wraps are still real training rows. Auto-flagging them as
    # augmented hid the ~7k TR set behind the admin "Raw" filter.
    is_aug = bool(rec.get("is_augmented"))
    if varyant_l in {"prefix", "suffix", "prefix_suffix"} or rec.get("ascii_twin"):
        is_aug = True
    pair = rec.get("source_pair_tr_id")
    if pair is not None and not isinstance(pair, int):
        try:
            pair = int(pair)
        except (TypeError, ValueError):
            pair = None

    out: dict[str, Any] = {
        "id": rec.get("id") if keep_id else None,
        "kayit_tipi": kayit_tipi,
        "intent_code": intent,
        "lang": lang,
        "mesaj": mesaj,
        "normalize_mesaj": normalize_text(
            repair_oem_mojibake(rec.get("normalize_mesaj") or "") or mesaj
        ).lower(),
        "beklenen_sektor": sektor,
        "beklenen_mod": mod,
        "konu_etiketi": konu,
        "cevap": repair_oem_mojibake((rec.get("cevap") or "").strip()),
        "kaynak_url": kaynak_url_to_path(rec.get("kaynak_url")),
        "zorluk": zorluk,
        "varyant": varyant,
        "is_augmented": is_aug,
        "source_pair_tr_id": pair,
    }
    # Keep resolver aligned with tagged fields
    out["intent_code"] = resolve_intent_from_record(out)
    if kayit_tipi == KAYIT_TIPI_SOHBET and (rec.get("intent_code") or "").strip().lower() == "identity":
        out["intent_code"] = "greeting"
        out["konu_etiketi"] = out.get("konu_etiketi") or "identity"
    return out


def compact_ids(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    order = {
        KAYIT_TIPI_SOHBET: 0,
        KAYIT_TIPI_KURUMSAL: 1,
        KAYIT_TIPI_FALLBACK: 2,
        KAYIT_TIPI_HIZMET: 3,
    }
    sorted_rows = sorted(
        rows,
        key=lambda r: (
            order.get(r.get("kayit_tipi"), 9),
            r.get("intent_code") or "",
            r.get("lang") or "",
            r.get("mesaj") or "",
            r.get("id") or 0,
        ),
    )
    old_to_new: dict[int, int] = {}
    for new_id, rec in enumerate(sorted_rows, start=1):
        old = rec.get("id")
        if isinstance(old, int):
            old_to_new[old] = new_id
        rec["id"] = new_id
    for rec in sorted_rows:
        pair = rec.get("source_pair_tr_id")
        if isinstance(pair, int) and pair in old_to_new:
            rec["source_pair_tr_id"] = old_to_new[pair]
        elif pair is not None and pair not in old_to_new:
            rec["source_pair_tr_id"] = None
    return sorted_rows
