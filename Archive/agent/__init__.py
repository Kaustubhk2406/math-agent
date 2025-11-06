import os
from dotenv import load_dotenv
from openai import OpenAI
import logging

# Load environment variables (API keys)
load_dotenv()

# --- Configuration ---
LLM_MODEL = os.getenv("LLM_MODEL", "gpt-4-turbo")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
TAVILY_API_KEY = os.getenv("TAVILY_API_KEY")

# --- Clients ---
# Initialize OpenAI Client for LLM calls (Guardrails, Generator)
try:
    llm_client = OpenAI(api_key=OPENAI_API_KEY)
except Exception:
    logging.warning("OpenAI client not initialized. Check OPENAI_API_KEY in .env")

# Note: LangChain/LangGraph will handle its own LLM initialization