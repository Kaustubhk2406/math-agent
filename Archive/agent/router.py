import operator
from typing import TypedDict, Annotated, List
from langgraph.graph import StateGraph, END, START
import os
import logging
from pydantic import BaseModel, Field

# --- NEW LIVE KB IMPORT (FAISS/QDRANT) ---
from agent.knowledge_base import check_knowledge_base_live 
from agent.web_search import run_web_search_live # <-- NEW LIVE WEB SEARCH IMPORT

# Import the Guardrail Node (Assumed to be patched and working)
from agent.guardrails import input_guardrail_node 

# --- 1. Define Agent State (The data container) ---
class AgentState(TypedDict):
    """Represents the state of the math agent workflow."""
    question: str
    guardrail_flags: dict
    route_decision: str # "PASS", "BLOCKED", "KB_HIT", "WEB_SEARCH", "HITL", "GENERATE"
    context: List[str] # Context retrieved from KB or Web
    solution_steps: List[dict] # Final generated step-by-step solution
    confidence_score: float

# --- 2. Tool/Node Definitions ---

# *** OLD MOCK KB SEARCH FUNCTION DELETED HERE ***

# Mock Tool: Solution Generation (Will be replaced with DSPy logic later)
def generate_solution(state: AgentState) -> AgentState:
    """Generates the final step-by-step solution based on context."""
    question = state["question"]
    context = state["context"]
    
    # We must determine the source from the context
    context_start = context[0] if context else ""
    source_label = "KB" if context_start.startswith("KB") else "Web/MCP"

    print(f"--- Generating Solution from Source: {source_label} ---")

    # Mock solution structure
    solution_steps = [
        {"step_number": 1, "description": f"Retrieved context from {source_label}: {context_start}", "explanation": "Context Found"},
        {"step_number": 2, "description": f"Simplified step-by-step math for: {question}", "explanation": "Generated Steps"},
    ]
    
    # *** FIX: Must pass 'question' back to the final state ***
    return {
        "question": question,
        "solution_steps": solution_steps,
        "route_decision": "FINAL" # Indicate completion
    }

# --- 3. LangGraph Routing Definition ---

# Define the conditional edges
def route_guardrail(state: AgentState):
    """Routes based on the Input Guardrail result."""
    return state["route_decision"]

def route_kb_check(state: AgentState):
    """Routes after Knowledge Base check."""
    return state["route_decision"]

def route_web_search(state: AgentState):
    """Routes after Web Search check."""
    return state["route_decision"]


# Build the Graph
def build_math_agent_graph():
    """Builds and compiles the Math Routing Agent LangGraph."""
    workflow = StateGraph(AgentState)

    # 1. Define Nodes
    workflow.add_node("guardrail", input_guardrail_node)
    # *** THIS LINE IS UPDATED TO USE THE LIVE KB FUNCTION ***
    workflow.add_node("kb_search", check_knowledge_base_live) 
    # *** THIS LINE IS UPDATED TO USE THE LIVE WEB SEARCH FUNCTION ***
    workflow.add_node("web_search", run_web_search_live) 
    workflow.add_node("generate", generate_solution)

    # 2. Define Edges
    # Start -> Guardrail
    workflow.add_edge(START, "guardrail")

    # Guardrail -> Router (Conditional)
    workflow.add_conditional_edges(
        "guardrail",
        route_guardrail,
        {
            "PASS": "kb_search",
            "BLOCKED": END # If blocked, the workflow stops
        }
    )

    # KB Search -> Router (Conditional)
    workflow.add_conditional_edges(
        "kb_search",
        route_kb_check,
        {
            "KB_HIT": "generate",
            "WEB_SEARCH": "web_search"
        }
    )

    # Web Search -> Router (Conditional)
    workflow.add_conditional_edges(
        "web_search",
        route_web_search,
        {
            "GENERATE": "generate", # High confidence
            "HITL": END            # Low confidence -> End for Human Review
        }
    )

    # Generate -> End
    workflow.add_edge("generate", END)

    # Compile the graph
    app = workflow.compile()
    return app