from functools import lru_cache
from langchain_qdrant import FastEmbedSparse, QdrantVectorStore, RetrievalMode
from langchain_huggingface import HuggingFaceEmbeddings
from qdrant_client import QdrantClient, models
from config.models import *

@lru_cache(maxsize=1)
def get_dense_embedd() -> HuggingFaceEmbeddings:
    return HuggingFaceEmbeddings(model_name=dense_embedding_model)

@lru_cache(maxsize=1)
def get_sparse_embedd() -> FastEmbedSparse:
    return FastEmbedSparse(model_name="Qdrant/bm25")

_default_client = None

def create_client() -> QdrantClient:
    return QdrantClient(":memory:")

def _resolve_client(client: QdrantClient | None = None) -> QdrantClient:
    global _default_client
    if client is not None:
        return client
    if _default_client is None:
        _default_client = create_client()
    return _default_client

_dim = None
def get_embedding_dim() -> int:
    global _dim
    if _dim is None:
        _dim = len(get_dense_embedd().embed_query("dim_check"))
    return _dim

def ensure_collection(client: QdrantClient | None = None):
    c = _resolve_client(client)
    if not c.collection_exists("rag"):
        c.create_collection(
            collection_name="rag",
            vectors_config={"": models.VectorParams(size=get_embedding_dim(), distance=models.Distance.COSINE)},
            sparse_vectors_config={"langchain-sparse": models.SparseVectorParams()},
        )

def get_vectorstore(client: QdrantClient | None = None) -> QdrantVectorStore:
    c = _resolve_client(client)
    ensure_collection(c)
    return QdrantVectorStore(
        client=c,
        collection_name="rag",
        embedding=get_dense_embedd(),
        sparse_embedding=get_sparse_embedd(),
        retrieval_mode=RetrievalMode.HYBRID,
        vector_name="",
        sparse_vector_name="langchain-sparse",
    )

def delete_collection(client: QdrantClient | None = None):
    c = _resolve_client(client)
    if c.collection_exists("rag"):
        c.delete_collection("rag")

async def get_db(docs, k=5, client: QdrantClient | None = None):
    c = _resolve_client(client)
    delete_collection(c)
    vs = get_vectorstore(c)
    await vs.aadd_documents(docs)
    return vs.as_retriever(search_kwargs={"k": k})

