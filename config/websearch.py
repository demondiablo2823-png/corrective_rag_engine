from langchain_core.documents import Document
from langchain_tavily import TavilySearch

async def search(query, api_key: str = ""):
    key = (api_key or "").strip()
    if not key:
        return []
    try:
        web_search = TavilySearch(max_results=3, tavily_api_key=key)
        response = await web_search.ainvoke(query)
        doc = []
        for r in response.get("results", []):
            doc.append(
                Document(
                    page_content=r["content"],
                    metadata={
                        "title": r.get("title", "Web Source"),
                        "source": r.get("url", "")
                    }
                )
            )
        return doc
    except Exception:
        return []
