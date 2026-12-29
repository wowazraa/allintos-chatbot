import os
from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import BaseModel
from sqlalchemy.orm import Session
from sqlalchemy import func, or_, select
from app.db.database import get_allintos_db, Intent, QaEmbedding, EMBEDDING_DIM
from app.services.embedder import get_embedder

router = APIRouter(prefix="/admin", tags=["admin"])


def _compute_embedding(question: str) -> list[float]:
    """Real semantic embedding for a QA row, so it's findable by chat
    retrieval as soon as it's created/edited — not a zero-vector
    placeholder that never surfaces in similarity search."""
    try:
        embedder = get_embedder()
        vector = embedder.encode_dense([question])[0]
        return [float(value) for value in vector]
    except Exception as exc:  # embedding model unavailable — don't block the write
        print(f"[admin_qa] Embedding computation failed, using zero vector: {exc}")
        return [0.0] * EMBEDDING_DIM


def verify_token(request: Request):
    auth_header = request.headers.get("Authorization")
    token = os.getenv("ADMIN_API_TOKEN", "super-secret")
    if not auth_header or auth_header != f"Bearer {token}":
        raise HTTPException(status_code=401, detail="Unauthorized")


class CreateQaEmbeddingRequest(BaseModel):
    question: str
    answer: str
    language: str = "tr"
    intent_id: int
    is_augmented: bool = False


class UpdateQaEmbeddingRequest(BaseModel):
    question: str | None = None
    answer: str | None = None
    language: str | None = None
    intent_id: int | None = None
    is_augmented: bool | None = None


@router.get("/qa_embeddings")
def list_qa_embeddings(
    request: Request,
    db: Session = Depends(get_allintos_db),
    _ = Depends(verify_token),
):
    page = int(request.query_params.get("page", 1))
    page_size = int(request.query_params.get("page_size", 20))
    intent_id = request.query_params.get("intent_id")
    is_augmented = request.query_params.get("is_augmented")
    search = request.query_params.get("search", "").strip()
    language = request.query_params.get("language")

    filters = []
    if intent_id:
        filters.append(QaEmbedding.intent_id == int(intent_id))
    if is_augmented:
        filters.append(QaEmbedding.is_augmented == (is_augmented.lower() == "true"))
    if language:
        filters.append(QaEmbedding.language == language)
    if search:
        pattern = f"%{search}%"
        filters.append(or_(QaEmbedding.question.ilike(pattern), QaEmbedding.answer.ilike(pattern)))

    total = db.scalar(select(func.count()).select_from(QaEmbedding).where(*filters))
    rows = db.scalars(
        select(QaEmbedding)
        .where(*filters)
        .order_by(QaEmbedding.created_at.desc(), QaEmbedding.id.desc())
        .offset((page - 1) * page_size)
        .limit(page_size)
    ).all()

    return {
        "data": [
            {
                "id": qa.id,
                "question": qa.question,
                "answer": qa.answer,
                "language": qa.language,
                "intent_id": qa.intent_id,
                "is_augmented": qa.is_augmented,
                "created_at": qa.created_at.isoformat() if qa.created_at else None,
                "updated_at": getattr(qa, "updated_at", None).isoformat() if getattr(qa, "updated_at", None) else None,
            }
            for qa in rows
        ],
        "meta": {
            "page": page,
            "page_size": page_size,
            "total": int(total or 0),
            "total_pages": (int(total or 0) + page_size - 1) // page_size,
        }
    }


@router.get("/qa_embeddings/search")
def search_qa_embeddings(
    request: Request,
    db: Session = Depends(get_allintos_db),
    _ = Depends(verify_token),
):
    query_text = request.query_params.get("query", "").strip()
    if not query_text:
        return {"data": []}

    try:
        embedder = get_embedder()
        qvec = embedder.encode_dense([query_text])[0].tolist()
        distance_col = QaEmbedding.embedding.cosine_distance(qvec).label("distance")
        stmt = (
            select(QaEmbedding, Intent, distance_col)
            .join(Intent, QaEmbedding.intent_id == Intent.id)
            .where(QaEmbedding.embedding.is_not(None))
            .order_by(distance_col)
            .limit(5)
        )
        rows = db.execute(stmt).all()
        results = []
        for row in rows:
            qa = row[0]
            intent = row[1]
            dist = row[2]
            score = max(0.0, 1.0 - float(dist)) if dist is not None else 0.0
            results.append({
                "id": qa.id,
                "question": qa.question,
                "answer": qa.answer,
                "intent_code": intent.intent_code,
                "intentCode": intent.intent_code,
                "score": score,
            })
        return {"data": results}
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Arama hatası: {exc}")


@router.get("/qa_embeddings/{id}")
def get_qa_embedding(
    id: int,
    db: Session = Depends(get_allintos_db),
    _ = Depends(verify_token),
):
    qa = db.get(QaEmbedding, id)
    if not qa:
        raise HTTPException(status_code=404, detail="Soru-cevap kaydı bulunamadı.")

    return {
        "data": {
            "id": qa.id,
            "question": qa.question,
            "answer": qa.answer,
            "language": qa.language,
            "intent_id": qa.intent_id,
            "is_augmented": qa.is_augmented,
            "created_at": qa.created_at.isoformat() if qa.created_at else None,
            "updated_at": getattr(qa, "updated_at", None).isoformat() if getattr(qa, "updated_at", None) else None,
        },
        "meta": {}
    }


@router.post("/qa_embeddings")
def create_qa_embedding(
    req: CreateQaEmbeddingRequest,
    db: Session = Depends(get_allintos_db),
    _ = Depends(verify_token),
):
    db_intent = db.get(Intent, req.intent_id)
    if not db_intent:
        raise HTTPException(
            status_code=400,
            detail={"intent_id": "Belirtilen intent bulunamadı."}
        )

    new_qa = QaEmbedding(
        question=req.question,
        answer=req.answer,
        language=getattr(req, "language", "tr"),
        intent_id=req.intent_id,
        is_augmented=req.is_augmented,
        embedding=_compute_embedding(req.question),
    )
    db.add(new_qa)
    try:
        db.commit()
        db.refresh(new_qa)
    except Exception as exc:
        db.rollback()
        raise HTTPException(status_code=400, detail=f"Database error: {exc}")

    return {
        "data": {
            "id": new_qa.id,
            "question": new_qa.question,
            "answer": new_qa.answer,
            "language": new_qa.language,
            "intent_id": new_qa.intent_id,
            "is_augmented": new_qa.is_augmented,
            "created_at": new_qa.created_at.isoformat() if new_qa.created_at else None,
        },
        "meta": {}
    }


@router.put("/qa_embeddings/{id}")
@router.patch("/qa_embeddings/{id}")
def update_qa_embedding(
    id: int,
    req: UpdateQaEmbeddingRequest,
    db: Session = Depends(get_allintos_db),
    _ = Depends(verify_token),
):
    qa = db.get(QaEmbedding, id)
    if not qa:
        raise HTTPException(status_code=404, detail="Soru-cevap kaydı bulunamadı.")

    if req.intent_id is not None:
        intent = db.get(Intent, req.intent_id)
        if not intent:
            raise HTTPException(
                status_code=400,
                detail={"intent_id": "Belirtilen niyet bulunamadı."}
            )
        qa.intent_id = req.intent_id

    if req.question is not None and req.question != qa.question:
        qa.question = req.question
        qa.embedding = _compute_embedding(req.question)
    if req.answer is not None:
        qa.answer = req.answer
    if req.is_augmented is not None:
        qa.is_augmented = req.is_augmented

    try:
        db.commit()
        db.refresh(qa)
    except Exception as exc:
        db.rollback()
        raise HTTPException(status_code=400, detail=f"Database error: {exc}")

    return {
        "data": {
            "id": qa.id,
            "question": qa.question,
            "answer": qa.answer,
            "intent_id": qa.intent_id,
            "is_augmented": qa.is_augmented,
            "created_at": qa.created_at.isoformat() if qa.created_at else None,
        },
        "meta": {}
    }


@router.delete("/qa_embeddings/{id}")
def delete_qa_embedding(
    id: int,
    db: Session = Depends(get_allintos_db),
    _ = Depends(verify_token),
):
    qa = db.get(QaEmbedding, id)
    if not qa:
        raise HTTPException(status_code=404, detail="Soru-cevap kaydı bulunamadı.")

    db.delete(qa)
    try:
        db.commit()
    except Exception as exc:
        db.rollback()
        raise HTTPException(status_code=400, detail=f"Database error: {exc}")

    return {"status": "success", "message": "Soru-cevap kaydı başarıyla silindi."}
