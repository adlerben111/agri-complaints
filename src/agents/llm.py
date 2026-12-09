"""Optional LLM access through LangChain. Without credentials the system runs deterministically."""
import os
from ..config import LLM_PROVIDER, LLM_MODEL


def get_llm():
    try:
        if LLM_PROVIDER == "anthropic" and os.getenv("ANTHROPIC_API_KEY"):
            from langchain_anthropic import ChatAnthropic
            return ChatAnthropic(model=LLM_MODEL or "claude-sonnet-4-5", temperature=0.2)
        if LLM_PROVIDER == "openai" and os.getenv("OPENAI_API_KEY"):
            from langchain_openai import ChatOpenAI
            return ChatOpenAI(model=LLM_MODEL or "gpt-4o-mini", temperature=0.2)
    except Exception as e:  # missing package etc.
        print(f"[llm] could not initialise LLM ({e}); using templates")
    return None
