# agent/web_search.py - Live Web Search (MCP Concept)
import os
import logging
import json # Import json for DSPy output parsing (necessary for the generator node)
from typing import Dict, List
# FIX: Import the universally accessible Tavily tool result wrapper for older LangChain versions
from langchain_community.tools import TavilySearchResults 
from pydantic import BaseModel, Field # We use pydantic for structure definition only

# Ensure environment variables (TAVILY_API_KEY) are loaded
from dotenv import load_dotenv
load_dotenv()

logger = logging.getLogger(__name__)

# --- Configuration ---
TAVILY_API_KEY = os.getenv("TAVILY_API_KEY") 

# Initialize the Tavily Tool *Safely* at startup
if not TAVILY_API_KEY:
    logger.warning("TAVILY_API_KEY is missing. Web search will fail.")
    # Initialize a dummy object to prevent startup crash
    SEARCH_ENGINE = None 
else:
    # Initialize the Tavily Tool with the API key explicitly
    # Use max_results=5 to gather enough context for the LLM
    try:
        SEARCH_ENGINE = TavilySearchResults(api_key=TAVILY_API_KEY, max_results=5)
    except Exception as e:
        logger.error(f"Failed to initialize Tavily Tool: {e}")
        SEARCH_ENGINE = None


# --- Web Search Tool Logic (Replaces Mock Node) ---
def run_web_search_live(state: dict) -> dict:
    """
    LangGraph node function to perform live web search via Tavily.
    Emulates the MCP search/fetch pattern by checking result quality.
    """
    question = state["question"]
    
    # Check 1: If initialization failed due to missing key, route directly to HITL
    if SEARCH_ENGINE is None:
        logger.error("Web search engine unavailable. Routing to HITL.")
        return {**state, "route_decision": "HITL"}

    try:
        # 1. Perform Search using the Tavily Tool (returns structured string results)
        search_results_str = SEARCH_ENGINE.invoke(question)

        # 2. Extract and Concatenate (Emulating MCP fetch)
        context_list = []
        high_quality_count = 0
        
        # Simple parsing logic for the TavilySearchResults output format
        results = search_results_str.split("Source: ")
        
        for i, result in enumerate(results[1:]):
            # Extract content after the "Snippet:" tag
            snippet = result.split("Snippet: ")[-1].strip()
            context_list.append(f"Web Context Snippet {i+1}: {snippet}")
            
            # Simple Confidence Heuristic
            if len(snippet) > 150:
                 high_quality_count += 1
            
        context = ["\n".join(context_list)]
        
        # 3. Confidence Scoring & Routing
        # Confidence is high if at least 2 long, high-quality snippets were found.
        confidence_score = 0.5 + (high_quality_count * 0.1) 
        
        # If the confidence is high enough (e.g., >= 0.7), route to generation
        if confidence_score >= 0.7:
            route = "GENERATE"
        else:
            route = "HITL" 
        
        print(f"--- Web Search LIVE: Confidence={confidence_score:.2f}, HQ Snippets={high_quality_count}, Route={route} ---")

        return {
            "question": question,
            "context": context,
            "route_decision": route,
            "confidence_score": confidence_score
        }

    except Exception as e:
        logger.error(f"Tavily API or Search Error: {e}")
        # If the search API fails, route to HITL for expert review
        return {**state, "route_decision": "HITL"}