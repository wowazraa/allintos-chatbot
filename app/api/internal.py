from fastapi import APIRouter
from pydantic import BaseModel
from app.services.embedder import get_embedder

router = APIRouter()

class EmbedRequest(BaseModel):
    text: str

@router.post("/embed")
def generate_embedding(request: EmbedRequest):
    embedder = get_embedder()
    dense = embedder.encode_dense([request.text])
    # The result is (1, 1024), we need to return a list of floats
    vector = dense[0].tolist()
    return {"vector": vector}
