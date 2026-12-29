import cohere

def ranker(query, docs, top_n=5, api_key: str = ""):
    if not docs:
        return []
    key = (api_key or "").strip()
    if not key:
        return docs[:top_n]
    try:
        co = cohere.ClientV2(api_key=key)
        results = co.rerank(
            model="rerank-v3.5",
            query=query,
            documents=[doc.page_content for doc in docs],
            top_n=min(top_n, len(docs))
        ).results
        return [docs[r.index] for r in results]
    except Exception:
        return docs[:top_n]
