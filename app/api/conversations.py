from datetime import datetime
from typing import Any

from fastapi import APIRouter, Depends, Query
from sqlalchemy.orm import Session

from app.db.database import Conversation, Message, get_chat_db
from app.api.common import paginate

router = APIRouter(tags=["messages"])


def _serialize_message(msg: Message) -> dict[str, Any]:
    """Message ORM nesnesini frontend'in beklediği formata çevirir."""
    # Soru: role='user' content, Cevap: role='bot' content
    return {
        "id": msg.id,
        "conversationId": msg.conversation_id,
        "role": msg.role,
        "content": msg.content,
        # Frontend 'question'/'answer' olarak da bekleyebilir
        "question": msg.content if msg.role == "user" else None,
        "answer": msg.content if msg.role == "bot" else None,
        "intent": msg.intent,
        "source": msg.source,
        "confidence": msg.confidence,
        "status": "answered" if msg.intent else "unanswered",
        "createdAt": msg.created_at.isoformat() if msg.created_at else None,
    }


@router.get("/messages")
@router.get("/api/messages")
@router.get("/status")
@router.get("/api/status")
def list_messages(
    conversation_id: int | None = Query(None),
    session_id: str | None = Query(None),
    intent: str | None = Query(None, description="Intent kodu filtresi (örn: greeting, education_enrollment)"),
    start_date: str | None = Query(None, description="ISO 8601 başlangıç tarihi"),
    end_date: str | None = Query(None, description="ISO 8601 bitiş tarihi"),
    page: int = Query(1, ge=1),
    page_size: int = Query(20, ge=1, le=500, alias="page_size"),
    limit: int | None = Query(None, ge=1, le=500),
    offset: int = Query(0, ge=0),
    db: Session = Depends(get_chat_db),
):
    """Konuşma geçmişi — intent, tarih, oturum filtreleriyle."""
    # limit/offset veya page/page_size destekle
    effective_limit = limit if limit is not None else page_size
    effective_offset = offset if limit is not None else (page - 1) * page_size

    q = db.query(Message).order_by(Message.created_at.desc(), Message.id.desc())

    # conversation_id filtresi
    if conversation_id is not None:
        q = q.filter(Message.conversation_id == conversation_id)

    # session_id filtresi
    if session_id is not None and str(session_id).strip() not in ("", "null"):
        try:
            sid_int = int(session_id)
            q = q.join(Conversation, Conversation.id == Message.conversation_id).filter(
                Conversation.session_id == sid_int
            )
        except ValueError:
            q = q.filter(False)

    # intent filtresi — Message.intent sütununu kullan
    if intent is not None and intent.strip() != "":
        q = q.filter(Message.intent == intent.strip())

    # Tarih filtresi
    if start_date:
        try:
            dt_start = datetime.fromisoformat(start_date.replace("Z", "+00:00"))
            q = q.filter(Message.created_at >= dt_start)
        except ValueError:
            pass
    if end_date:
        try:
            dt_end = datetime.fromisoformat(end_date.replace("Z", "+00:00"))
            q = q.filter(Message.created_at <= dt_end)
        except ValueError:
            pass

    items, total = paginate(q, effective_limit, effective_offset)
    return {
        "data": [_serialize_message(m) for m in items],
        "meta": {
            "total": total,
            "totalItems": total,
            "page": page,
            "pageSize": effective_limit,
            "limit": effective_limit,
            "offset": effective_offset,
        },
    }
