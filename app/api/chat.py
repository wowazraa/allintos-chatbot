"""POST /api/chat — ana sohbet endpoint'i."""

from __future__ import annotations

import re
import time
from functools import lru_cache

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.orm import Session

from app.core.config import get_allintos_site_url
from app.db.database import get_chat_db
from app.schemas import ChatLogRequest, ChatTurnRequest, ChatTurnResponse
from app.services.fallback_service import build_chat_reply, normalize_reply_lang
from app.services.intent_url_service import resolve_intent_url
from app.services.session_service import ensure_chat_session, persist_chat_turn
from app.services.shadow_read_service import maybe_schedule_shadow_read

router = APIRouter(tags=["chat"])


@lru_cache(maxsize=1)
def _get_bot():
    from app.services.pipeline_service import V2IntentPipeline

    return V2IntentPipeline()


def sanitize_input(query: str) -> str:
    return re.sub(r"(\w){2,}(?=\s|$)", r"", query.strip())


@router.post("/chat", response_model=ChatTurnResponse, status_code=status.HTTP_200_OK)
def chat_turn(body: ChatTurnRequest, db: Session = Depends(get_chat_db)):
    msg = sanitize_input(body.clean_message)
    if not msg:
        raise HTTPException(400, "message or query is required")

    session_name = body.external_session_id or "chat-api"
    db_session_id = ensure_chat_session(
        db,
        session_id=body.session_id,
        user_identifier=body.user_identifier,
        session_name=session_name,
    )
    if body.external_session_id:
        pipeline_session_id = f"ext-{body.external_session_id}"
    else:
        pipeline_session_id = f"api-{db_session_id}"

    reply_lang = normalize_reply_lang(body.lang)

    t0 = time.perf_counter()
    try:
        bot = _get_bot()
        # Sayfa dili ve kullanıcı seçimi force_lang olarak iletilir
        resp = bot.run(msg, session_id=pipeline_session_id, force_lang=reply_lang)
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(503, f"router unavailable: {exc}") from exc

    latency_ms = int(round((time.perf_counter() - t0) * 1000))
    layer = resp.layer
    st = resp.status
    sector = resp.sector
    sub_intent = resp.sub_intent
    confidence = float(resp.confidence_score)

    reply_lang = normalize_reply_lang(body.lang or resp.detected_language or reply_lang)

    is_standard_msg = False
    if resp.response_message:
        _resp_msg = resp.response_message
        if _resp_msg.startswith("Talebinizi") or "kapsamımız dışındadır" in _resp_msg or "MSG_OOD_GATE" in _resp_msg or "eşleşme bulamadım" in _resp_msg:
            is_standard_msg = True

    url = (resp.redirect_url or "").strip() or None
    if st == "INFO":
        if reply_lang == "en" and resp.response_message and any(w in resp.response_message for w in ["sektöründe", "Talebinizi", "Merhaba", "yönlendiriyorum", "değerlendirmesine", "sektörüyle"]):
            reply = build_chat_reply(st, sector, url, lang="en")
        else:
            reply = resp.response_message or build_chat_reply(st, sector, url, lang=reply_lang)
    elif st == "SUCCESS" and (sector or "").strip().lower() not in ("", "ood"):
        url = resolve_intent_url(sector, st) or url
        if resp.response_message and not is_standard_msg:
            if reply_lang == "en" and any(w in resp.response_message for w in ["sektöründe", "Talebinizi", "Merhaba", "yönlendiriyorum", "değerlendirmesine", "sektörüyle"]):
                reply = build_chat_reply(st, sector, url, lang="en")
            else:
                reply = resp.response_message
        elif resp.response_message:
            if reply_lang == "en" and any(w in resp.response_message for w in ["sektöründe", "Talebinizi", "Merhaba", "yönlendiriyorum", "değerlendirmesine", "sektörüyle"]):
                reply = build_chat_reply(st, sector, url, lang="en")
            else:
                reply = resp.response_message
        else:
            reply = build_chat_reply(st, sector, url, lang=reply_lang)
    elif resp.response_message:
        if reply_lang == "en" and any(w in resp.response_message for w in ["sektöründe", "Talebinizi", "Merhaba", "yönlendiriyorum", "değerlendirmesine", "sektörüyle"]):
            reply = build_chat_reply(st, sector, url, lang="en")
        else:
            reply = resp.response_message
    else:
        reply = build_chat_reply(st, sector, None, lang=reply_lang)
        url = None

    # DDX sorgusu tespiti (ddx, ddx nedir, ddx+, dijital olgunluk endeksi vb.)
    processed_intent = getattr(resp, "processed_intent", "") or ""
    is_ddx_inquiry = (
        processed_intent.strip().lower() in ("ddx", "dijital_donusum", "dijital_olgunluk")
        or (sector or "").strip().lower() in ("ddx", "dijital_donusum", "dijital_olgunluk")
        or bool(re.search(
            r"\b(ddx|ddx\+|dijital\s*d[oö]n[uü][sş][uü]m\s*(endeksi?|indeksi?)|dijital\s*olgunluk(\s*testi|\s*indeksi|\s*seviyesi|\s*değerlendirmesi)?|digital\s*transformation\s*index|digital\s*maturity)\b",
            msg,
            re.IGNORECASE,
        ))
        or bool(
            reply
            and any(
                phrase in reply.lower()
                for phrase in (
                    "tüsside metodolojisine dayanan",
                    "tusside metodolojisine dayanan",
                    "dijital olgunluk indeksi",
                    "dijital dönüşüm seviyesini",
                    "dijital donusum seviyesini",
                )
            )
        )
    )

    # Kurumsal tanıtım, DDX terimleri, TÜBİTAK/TÜSSİDE ve kurumsal metodoloji sorguları tespiti
    # Ofis, adres, telefon, KVKK gibi salt bilgi/lokasyon soruları hariç tutulur!
    is_static_info_query = bool(re.search(
        r"\b(ofis|adres|nerede|telefon|iletisim|iletişim|numara|numaranız|numaraniz|ulaş|ulas|kvkk|aydinlatma|aydınlatma|saatleri|calisma|çalışma)\b",
        msg,
        re.IGNORECASE,
    ))
    is_corporate_inquiry = (
        not is_static_info_query
        and (
            is_ddx_inquiry
            or layer == "k0"
            or (sub_intent or "").strip().lower() == "corporate_info.general"
            or bool(re.search(
                r"\b(allintos\s*(nedir|kimdir|hakkında|hakkinda|ne\s*iş\s*yapar|ne\s*yapar)|what\s*is\s*allintos|who\s*is\s*allintos|tell\s*me\s*about\s*allintos|"
                r"hizmetleriniz(\s*neler|\s*nelerdir)?|faaliyetleriniz|ne\s*yapıyorsunuz|ne\s*yapiyorsunuz|neler\s*yapıyorsunuz|neler\s*yapiyorsunuz|"
                r"what\s*services|services\s*do\s*you\s*(provide|offer)|"
                r"t[uü]bitak|t[uü]sside|b[uü]y[uü]mevizyon|buyumevizyon|vizyon(unuz)?|misyon(unuz)?|"
                r"geli[sş]im\s*alan[ıi]|yol\s*haritas[ıi]|olgunluk\s*seviye)\b",
                msg,
                re.IGNORECASE,
            ))
            or (
                processed_intent.strip().lower() in (
                    "allintos nedir", "allintos kimdir", "hizmetleriniz neler", "neler yapıyorsunuz", "what is allintos",
                    "tubitak", "tübitak", "tubitak nedir", "tübitak tüsside", "tusside", "tüsside", "vizyonunuz nedir", "misyonunuz"
                )
            )
            or bool(
                reply
                and any(
                    term in reply.lower()
                    for term in (
                        "tüsside", "tusside", "büyümevizyon", "buyumevizyon", "tübitak", "tubitak", "ddx değerlendirmesi"
                    )
                )
            )
        )
    )

    # Kullanıcı isteği: Kurumsal intent soruları HERHANGİ BİR LİNKE YÖNLENDİRMESİN (url = None)
    # Ancak contact_request akışında belirlenen iletişim linki korunur
    if sub_intent != "contact_request":
        if is_corporate_inquiry:
            url = None
        elif is_ddx_inquiry and not url:
            base_site = get_allintos_site_url().rstrip("/")
            url = f"{base_site}/dijital-olgunluk" if base_site else "/dijital-olgunluk"

    if reply_lang == "en" and url and "lang=en" not in url:
        sep = "&" if "?" in url else "?"
        url = f"{url}{sep}lang=en"

    replies_list = []
    # Consultative Discovery Prompt — Yalnızca kullanıcı somut bir destek/sektör/çözüm veya Kurumsal/DDX sorduğunda
    valid_consulting_sectors = {
        "bilisim", "egitim", "eglence", "saglik", "turizm",
        "turquality", "e_turquality", "dijital_donusum", "ddx",
    }
    is_greeting_or_chitchat = (
        (sub_intent or "").startswith(("chitchat", "ood"))
        or sub_intent in ("contact_request", "ood.none", "ood.restricted")
        or (
            not is_corporate_inquiry
            and (sector or "").strip().lower() not in valid_consulting_sectors
        )
        or bool(re.search(
            r"\b(merhaba|merhabalar|selam|selamlar|slm|sa|as|sea|ase|günaydın|gunaydin|"
            r"iyi\s+günler|iyi\s+gunler|iyi\s+akşamlar|iyi\s+aksamlar|kolay\s+gelsin|"
            r"teşekkür|tesekkur|sağol|sagol|thanks|thank\s+you|hello|hi|hey)\b",
            msg.lower(),
        ))
    )

    state = bot._session.get_state(pipeline_session_id)
    is_in_lead_flow = bool(state and state.get("lead_step"))
    is_lead_contact = sub_intent == "contact_request"

    if (
        st in ("INFO", "SUCCESS")
        and not is_greeting_or_chitchat
        and not is_standard_msg
        and not is_in_lead_flow
        and not is_lead_contact
        and reply
    ):
        current_topic = "corporate" if is_corporate_inquiry else (sector or sub_intent or "general")
        needs_discovery = (
            state is not None
            and not state.get("lead_step")
        )
        if needs_discovery:
            from app.services.lead_capture import get_prompt_settings
            prompts = get_prompt_settings()
            if reply_lang == "en":
                discovery_msg = prompts.get("chatbot_discovery_en") or (
                    "What specific project or objective do you have in mind for this solution? "
                    "Feel free to briefly describe your goal, and we can prepare a tailored roadmap for you."
                )
            else:
                discovery_msg = prompts.get("chatbot_discovery_tr") or (
                    "Bu desteği veya çözümü hangi projeniz için düşünüyorsunuz? "
                    "Dilerseniz hedefinizi kısaca belirtin, size özel bir yol haritası oluşturalım."
                )
            replies_list = [reply, discovery_msg]
            reply = reply + "\n---\n" + discovery_msg
            state["lead_step"] = "discovery"
            state["lead_lang"] = reply_lang
            state["lead_topic"] = current_topic
        else:
            replies_list = [reply]
    else:
        replies_list = [reply]

    saved = persist_chat_turn(
        db,
        ChatLogRequest(
            user_identifier=body.user_identifier,
            session_name=session_name,
            session_id=db_session_id,
            user_message=msg,
            bot_message=reply,
            intent=sub_intent,
            layer_hit=layer,
            confidence=confidence,
            response_ms=latency_ms,
            source="api",
        ),
    )

    maybe_schedule_shadow_read(
        query=msg,
        local_sector=sector,
        local_status=st,
        local_confidence=confidence,
        local_layer=layer,
    )

    return ChatTurnResponse(
        reply=reply,
        url=url,
        session_id=saved.session_id,
        replies=replies_list,
    )
