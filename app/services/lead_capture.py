"""Collect name+email in chat and POST the same contact inbox as the site form."""

from __future__ import annotations

import json
import os
import re
import time
import urllib.error
import urllib.request
from typing import Any

from app.core.config import get_allintos_site_url, load_dotenv
from app.core.k1_guardrails import match_any_sector, match_strict_sector
from app.services.k0_corporate_info import _has_definition_pattern
from app.services.session_service import SessionService

EMAIL_RE = re.compile(r"[^\s@]+@[^\s@]+\.[^\s@]+")
PHONE_RE = re.compile(r"(?:\+?90\s*|0)?5\d{2}[\s.-]?\d{3}[\s.-]?\d{2}[\s.-]?\d{2}")
CANCEL_RE = re.compile(
    r"^\s*(please\s+|l[uü]tfen\s+|i\s+want\s+to\s+|istemiyorum\s+)?"
    r"("
    r"no(\s+(thanks?|thank\s+you|need|way|i\s+don'?t|problem))?|"
    r"nope|nah|not\s+now|not\s+really|not\s+interested|no\s*need|"
    r"(i\s+)?don'?t\s+(want|need)(\s+to)?|"
    r"never\s*mind|nevermind|"
    r"cancel(led|ing|ation)?|"
    r"stop(ped|ping)?|"
    r"abort|skip|pass|quit|exit|"
    r"hay[iı]r(\s+(te[sş]ekk[uü]rler?|sa[gğ]ol(?:un)?))?|"
    r"yok(\s+(sa[gğ]ol(?:un)?|te[sş]ekk[uü]rler?|istemiyorum|istemem|gerek\s*yok))?|"
    r"istemiyorum|istemem|istemiyom|gerek\s*yok|gerek\s*kalmad[iı]|olmaz|"
    r"vazge[cç](tim)?(\s+etmek\s+istiyorum)?|"
    r"iptal(\s+(et|etmek\s+istiyorum|edin))?|"
    r"bo[sş]ver|kals[iı]n|sonra|[sş]imdi\s+de[gğ]il|pas(\s+ge[cç])?|ge[cç]|"
    r"[cç][iı]k([iı][sş])?|kapat|"
    r"dur(?:dur)?(\s+(istiyorum|l[uü]tfen))?|b[iı]rak|yeter"
    r")"
    r"(\s+(it|this|that|please|thanks?|thank\s+you|l[uü]tfen|art[iı]k|[sş]imdi|sa[gğ]ol(?:un)?))?"
    r"\s*[.!,?]*\s*$",
    re.IGNORECASE,
)

_REFUSAL_TOKENS = {
    "no", "nope", "nah", "none", "na", "n/a", "not now", "no thanks", "no thank you",
    "stop", "stopped", "stopping", "stop it", "stop please", "please stop",
    "cancel", "canceled", "cancelled", "canceling", "cancel it", "cancel please", "please cancel",
    "quit", "exit", "abort", "skip", "pass",
    "hayir", "hayır", "yok", "yoktur", "istemiyorum", "istemem", "istemiyom",
    "gerek yok", "olmaz", "vazgectim", "vazgeçtim", "vazgec", "vazgeç",
    "iptal", "iptal et", "bosver", "boşver", "kalsin", "kalsın", "sonra",
    "pas", "gec", "geç", "dur", "durdur", "yeter", "birak", "bırak",
    "cik", "çık", "cikis", "çıkış", "kapat"
}

_AFFIRMATIVE_TOKENS = {
    "ok", "okay", "tamam", "peki", "olur", "yes", "evet", "sure", "tabi",
    "tabii", "tabiki", "tabiiki", "anladim", "anladım", "pekiyi", "he", "hı", "hıhı"
}

_FILLER_TOKENS = {
    "merhaba", "selam", "hello", "hi", "hey", "test", "deneme", "help", "yardim",
    "yardım", "bilgi", "info", "admin", "asdf", "qwer", "123", "1234"
}

_QUESTION_TOKENS = {
    "why", "what", "how", "who", "neden", "niye", "nicin", "niçin", "ne",
    "nasil", "nasıl", "kim", "kimsiniz"
}
SOFTWARE_RE = re.compile(
    r"yazılım|yazilim|sistem|otomasyon|platform|software|automation",
    re.IGNORECASE,
)
GOODBYE_RE = re.compile(
    r"g[oö]r[uü][sş]mek\s+[uü]zere|ho[sş][cç]a\s*kal|iyi\s+[cç]al[iı][sş]malar|"
    r"bye|goodbye",
    re.IGNORECASE,
)
CONTACT_SHORT_RE = re.compile(
    r"^(ileti[sş]im|contact|uzman|dan[iı][sş]man|"
    r"g[oö]r[uü][sş]me|kons[uü]ltasyon|consultation|randevu)"
    r"(\s+(bilgi(leri|niz)?|formu|sayfas[iı]|iste[rg]im))?"
    r"\s*[?!.]*$",
    re.IGNORECASE,
)
CONTACT_RE = re.compile(
    r"uzman\s*g[oö]r[uü][sş]mesi|"
    r"uzman\s+(ile|la|biriy\w*|birisiyle|birine|bir\s+kisiyle)|"
    r"(bir\s+)?uzman(\s+(ariyorum|istiyorum|laz[iı]m|bulmak))|"
    r"g[oö]r[uü][sş]me\s*planla|"
    r"g[oö]r[uü][sş]mek\s+istiyorum|"
    r"ileti[sş]im(\s+bilgi|\s+form)?"
    r"|ileti[sş]ime?\s*(ge[cç]|kur)|"
    r"sizinle\s*(g[oö]r[uü][sş]|ileti[sş]im)|"
    r"size\s+ula[sş]|"
    r"ula[sş]mak\s+istiyorum|"
    r"biriyle\s*g[oö]r[uü][sş]|"
    r"randevu\s*(almak|alabilir|istiyorum|isterim|alay[iı]m)|"
    r"book\s+(an\s+)?(expert|consultation)|"
    r"schedule\s+(a\s+)?consultation|"
    r"talk\s+to\s+(an\s+)?expert|"
    r"speak\s+with\s+(an?\s+)?(expert|someone|consultant)|"
    r"get\s+in\s+touch|"
    r"how\s+(can|do)\s+i\s+contact|"
    r"contact\s+(us|you|allintos)|"
    r"leave\s+(my\s+)?(name|email|details)",
    re.IGNORECASE,
)

_STEP = "lead_step"
_NAME = "lead_name"
_BODY = "lead_body"
_LANG = "lead_lang"
_TOPIC = "lead_topic"


def _inbox_url() -> str:
    load_dotenv()
    return (os.getenv("CONTACT_INBOX_API_URL") or "http://web:5000/api/contact-requests").strip()


def _contact_page_url() -> str:
    base = get_allintos_site_url().rstrip('/')
    return f"{base}/iletisim" if base else "/iletisim"


def _clear_lead(session: SessionService, session_id: str | None) -> None:
    state = session.get_state(session_id)
    if not state:
        return
    for key in (_STEP, _NAME, _BODY, _LANG, _TOPIC):
        state.pop(key, None)


def _result(
    query: str,
    *,
    t0: float,
    lang: str,
    message: str,
    url: str = "",
):
    from app.services.pipeline_service import V2PipelineResult

    return V2PipelineResult(
        query=query,
        retrieval=[],
        sector="info",
        sub_intent="contact_request",
        confidence_score=1.0,
        status="INFO",
        latency_ms=(time.perf_counter() - t0) * 1000,
        response_message=message,
        redirect_url=url,
        layer="rule",
        detected_language=lang,
        processed_intent="contact_request",
        preprocessed_query=query,
    )


def get_prompt_settings() -> dict[str, str]:
    from sqlalchemy import text
    try:
        from app.db.database import AllintosSessionLocal
        with AllintosSessionLocal() as db:
            row = db.execute(
                text(
                    "SELECT chatbot_discovery_tr, chatbot_discovery_en, "
                    "chatbot_ask_name_tr, chatbot_ask_name_en, "
                    "chatbot_ask_contact_tr, chatbot_ask_contact_en, "
                    "chatbot_success_tr, chatbot_success_en "
                    "FROM site_settings WHERE id = 1"
                )
            ).mappings().first()
            if row:
                return {k: str(v).strip() for k, v in row.items() if v}
    except Exception:
        pass
    return {}


def _msgs(lang: str) -> dict[str, str]:
    page = _contact_page_url()
    prompts = get_prompt_settings()
    if lang == "en":
        return {
            "ask_name": (
                "You can get in touch with our team via our Contact page. "
                "If you would like to leave a message right here, please share your full name."
            ),
            "ask_name_after_discovery": prompts.get("chatbot_ask_name_en") or (
                "To prepare a tailored roadmap for your project and have our specialist connect with you, "
                "could you please share your full name?"
            ),
            "ask_email": prompts.get("chatbot_ask_contact_en") or "Thanks {name}. What email address or phone number should we use to reach you?",
            "done": prompts.get("chatbot_success_en") or "Thank you {name}. Your information and request have been logged. Our specialist will contact you shortly.",
            "fail": "I could not save the request right now. Please use our contact form.",
            "cancel": "No problem! You can reach us anytime via our contact page, or let me know if there is anything else I can help you with.",
            "need_name": "Please share your full name (or type cancel if you would like to skip).",
            "need_email": "Please send a valid email address or phone number.",
            "page": page,
        }
    return {
        "ask_name": (
            "Allintos uzman ekibiyle iletişime geçmek için dilerseniz buradan adınızı ve soyadınızı yazabilirsiniz."
        ),
        "ask_name_after_discovery": prompts.get("chatbot_ask_name_tr") or (
            "Projenize uygun yol haritasını hazırlayıp uzmanımızın sizinle görüşebilmesi için adınızı ve soyadınızı paylaşabilir misiniz?"
        ),
        "ask_email": prompts.get("chatbot_ask_contact_tr") or "Teşekkürler {name}. Size ulaşabileceğimiz e-posta adresiniz veya telefon numaranız nedir?",
        "done": prompts.get("chatbot_success_tr") or "Teşekkürler {name}. Bilgileriniz ve talebiniz kaydedildi. Uzman danışmanımız en kısa sürede sizinle iletişime geçecektir.",
        "fail": "Talebinizi şu anda kaydedemedim. Lütfen iletişim sayfamızı kullanın.",
        "cancel": "Tabii ki, hiç sorun değil. Dilediğiniz zaman iletişim sayfamızdan bize ulaşabilir veya başka bir konuda yardımcı olmamı isterseniz sorabilirsiniz.",
        "need_name": "Lütfen adınızı ve soyadınızı yazın (veya geçmek için iptal yazabilirsiniz).",
        "need_email": "Lütfen geçerli bir e-posta veya telefon numarası yazın.",
        "page": page,
    }


def _post_inbox(payload: dict[str, Any]) -> bool:
    body = json.dumps(payload).encode("utf-8")
    request = urllib.request.Request(
        _inbox_url(),
        data=body,
        headers={"Content-Type": "application/json", "Accept": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=3.0) as response:
            return 200 <= response.status < 300
    except (urllib.error.URLError, TimeoutError, OSError):
        return False


def _normalized_contact_query(text: str) -> str:
    text = (text or "").strip().lower()
    text = re.sub(r"^(merhaba|selam|selamlar|merhabalar|hello|hi|hey)[,\s!]+", "", text)
    return re.sub(r"\s+", " ", text).strip()


def _is_contact_trigger(query: str) -> bool:
    if _has_definition_pattern(query):
        return False
    if GOODBYE_RE.search(query or ""):
        return False
    if SOFTWARE_RE.search(query) or match_strict_sector(query) or match_any_sector(query):
        return False
    compact = _normalized_contact_query(query)
    if CONTACT_SHORT_RE.match(compact):
        return True
    return bool(CONTACT_RE.search(compact) or CONTACT_RE.search(query or ""))


def _extract_contact_info(text: str) -> str | None:
    match = EMAIL_RE.search(text or "")
    if match:
        return match.group(0).strip().lower()
    phone_match = PHONE_RE.search(text or "")
    if phone_match:
        return phone_match.group(0).strip()
    return None


def try_contact_lead(
    *,
    session: SessionService,
    query: str,
    session_id: str | None,
    lang: str,
    t0: float,
):
    state = session.get_state(session_id)
    step = (state or {}).get(_STEP) if state else None
    copy = _msgs(lang if lang in ("tr", "en") else "tr")
    page = copy["page"]

    clean_q = (query or "").strip().lower()

    # Reddetme / vazgeçme / iptal kontrolü
    if step in ("discovery", "name", "email") and (clean_q in _REFUSAL_TOKENS or CANCEL_RE.match(query or "")):
        _clear_lead(session, session_id)
        return _result(query, t0=t0, lang=lang, message=copy["cancel"], url=page)

    # Kullanıcı yeni veya bağımsız bir soru soruyorsa lead akışını sıfırla
    if step in ("discovery", "name", "email"):
        is_new_question = (
            clean_q in _QUESTION_TOKENS
            or "?" in (query or "")
            or bool(re.search(r"\b(nedir|nelerdir|nasıl|nasil|hangi|ne kadar|fiyat|sektör|sektor|test|olgunluk|hastane|otel|pacs|hbys|lms|obs|about|what|how|why|who|kimsiniz)\b", query or "", re.IGNORECASE))
        )
        if is_new_question:
            _clear_lead(session, session_id)
            step = None

    if step == "discovery":
        # Kullanıcı hedefini belirtti
        if state is not None:
            state[_BODY] = f"Kullanıcı Hedefi/Projesi: {query[:2000]}"
            state[_STEP] = "name"
            state[_LANG] = lang
        return _result(
            query,
            t0=t0,
            lang=lang,
            message=copy["ask_name_after_discovery"],
            url=page,
        )

    if step == "name":
        contact_val = _extract_contact_info(query)
        name = EMAIL_RE.sub("", PHONE_RE.sub("", query)).strip(" ,.-")
        name_lower = name.lower()

        # Doğrudan ret kontrolü
        if name_lower in _REFUSAL_TOKENS or CANCEL_RE.match(query or ""):
            _clear_lead(session, session_id)
            return _result(query, t0=t0, lang=lang, message=copy["cancel"], url=page)

        # Hem isim hem telefon/e-posta birlikte verildiyse
        if contact_val and name and len(name) >= 2 and name_lower not in _REFUSAL_TOKENS and name_lower not in _AFFIRMATIVE_TOKENS:
            return _finish(query, session, session_id, name.title(), contact_val, t0, lang)
        if contact_val and not name:
            return _result(query, t0=t0, lang=lang, message=copy["need_name"], url="")

        # Onay/dolgu sözcüğü, tek harf, aşırı kısa veya isim olmayan kelimeler
        if (
            not name
            or len(name) < 2
            or name_lower in _AFFIRMATIVE_TOKENS
            or name_lower in _FILLER_TOKENS
            or name_lower in _QUESTION_TOKENS
            or (len(name.split()) == 1 and len(name) <= 2 and name_lower not in {"su", "al", "ed"})
            or not re.search(r"[a-zA-ZçğıöşüÇĞİÖŞÜ]", name)
        ):
            return _result(query, t0=t0, lang=lang, message=copy["need_name"], url="")

        if re.search(r"\b(ileti[sş]im|contact|bilgi|telefon|adres|merhaba|selam)\b", name, re.IGNORECASE):
            _clear_lead(session, session_id)
            return _result(query, t0=t0, lang=lang, message=copy["ask_name"], url="")

        formatted_name = name.title()
        if state is not None:
            state[_NAME] = formatted_name[:200]
            state[_STEP] = "email"
        return _result(
            query,
            t0=t0,
            lang=lang,
            message=copy["ask_email"].format(name=formatted_name),
            url="",
        )

    if step == "email":
        contact_val = _extract_contact_info(query)
        if not contact_val:
            existing_name = (state.get(_NAME) or "").strip()
            word = query.strip()
            if (
                existing_name
                and len(existing_name.split()) == 1
                and len(word.split()) == 1
                and len(word) >= 2
                and re.match(r"^[a-zA-ZçğıöşüÇĞİÖŞÜ]+$", word)
                and word.lower() not in _REFUSAL_TOKENS
                and word.lower() not in _AFFIRMATIVE_TOKENS
                and word.lower() not in _FILLER_TOKENS
                and word.lower() not in _QUESTION_TOKENS
            ):
                combined_name = f"{existing_name} {word}".title()
                state[_NAME] = combined_name
                return _result(
                    query,
                    t0=t0,
                    lang=lang,
                    message=copy["ask_email"].format(name=combined_name),
                    url="",
                )
            return _result(query, t0=t0, lang=lang, message=copy["need_email"], url="")
        name = (state.get(_NAME) or "").strip()
        return _finish(query, session, session_id, name, contact_val, t0, lang)

    if not _is_contact_trigger(query):
        return None

    topic = "expert_consultation" if re.search(
        r"uzman|expert|consultation|dan[iı][sş]man", query, re.IGNORECASE
    ) else "general"
    if state is not None:
        state[_BODY] = query[:4000]
        state[_LANG] = lang
        state[_TOPIC] = topic
        state[_STEP] = "name"
    return _result(query, t0=t0, lang=lang, message=copy["ask_name"], url="")


def _finish(
    query: str,
    session: SessionService,
    session_id: str | None,
    name: str,
    contact_val: str,
    t0: float,
    lang: str,
):
    state = session.get_state(session_id) or {}
    copy = _msgs(lang)
    page = copy["page"]
    formatted_name = name.title() if name else ""
    payload = {
        "name": formatted_name,
        "email": contact_val if "@" in contact_val else "",
        "phone": contact_val if "@" not in contact_val else "",
        "body": (state.get(_BODY) or query)[:4000],
        "topic": state.get(_TOPIC) or "expert_consultation",
        "source": "chatbot",
        "locale": lang if lang in ("tr", "en") else "tr",
        "source_path": "/chatbot",
        "kvkk_consent": True,
    }
    ok = _post_inbox(payload)
    _clear_lead(session, session_id)
    if not ok:
        return _result(query, t0=t0, lang=lang, message=copy["fail"], url=page)
    return _result(
        query,
        t0=t0,
        lang=lang,
        message=copy["done"].format(name=formatted_name),
        url="",
    )
