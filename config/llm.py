from langchain_groq import ChatGroq
from langchain_core.output_parsers import StrOutputParser
from config.models import *

def get_llm(api_key: str = ""):
    key = (api_key or "").strip()
    if not key:
        raise ValueError("Groq API key is required.")
    return ChatGroq(model=groq_model, api_key=key)

_output_parser = None
def output_parser():
    global _output_parser
    if _output_parser is None:
        _output_parser = StrOutputParser()
    return _output_parser
