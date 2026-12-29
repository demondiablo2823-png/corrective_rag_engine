from config.prompt import CRAG_PROMPT
from config.llm import get_llm, output_parser
from config.websearch import search
from retrieval.reRank import ranker
import asyncio

async def grade_document(query, doc, groq_api_key: str = ""):
    try:
        grade_chain = CRAG_PROMPT | get_llm(groq_api_key) | output_parser()
        response = await grade_chain.ainvoke({"question": query, "context": doc})
        return 1 if response.strip().lower().startswith('y') else 0
    except Exception:
        return 1

async def grade_all(query, document, groq_api_key: str = ""):
    if not document:
        return 'INCORRECT', []
    task = []
    for d in document:
        task.append(grade_document(query, d.page_content, groq_api_key=groq_api_key))
    grade = await asyncio.gather(*task)
    score = sum(grade) / len(grade) if grade else 0
    if score >= 0.7:
        accept = 'CORRECT'
    elif score <= 0.2:
        accept = 'INCORRECT'
    else:
        accept = 'AMBIGUOUS'
    return accept, grade



async def get_crag(query, document, groq_api_key: str = "", cohere_api_key: str = "", tavily_api_key: str = ""):
    accept, grade = await grade_all(query, document, groq_api_key=groq_api_key)

    final = []
    if accept in ('CORRECT', 'AMBIGUOUS'):
        final += [d for d, g in zip(document, grade) if g == 1]
    if accept == 'INCORRECT':
        final += await search(query, api_key=tavily_api_key)
    final = ranker(query, final, api_key=cohere_api_key)
    return final
