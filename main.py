from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Optional, List, Dict
from datetime import datetime
import logging
from fastapi.exceptions import HTTPException

# --- AGENT IMPORTS ---
# Assumes agent/__init__.py, agent/router.py, and agent/guardrails.py are present and patched
from agent.router import build_math_agent_graph, AgentState 
from agent import llm_client 

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(title="Math Routing Agent API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# --- Pydantic Models ---
class MathQuery(BaseModel):
    question: str
    user_id: Optional[str] = "anonymous"
    difficulty_level: Optional[str] = "medium"

class StepByStepSolution(BaseModel):
    step_number: int
    description: str
    formula: Optional[str] = None
    explanation: str

class MathResponse(BaseModel):
    query_id: str
    question: str
    source: str
    steps: List[StepByStepSolution]
    final_answer: str
    confidence_score: float
    timestamp: str
    guardrail_flags: Dict[str, str]

# --- Initialize the LangGraph Agent (Run once at startup) ---
math_agent_graph = None
if llm_client:
    try:
        math_agent_graph = build_math_agent_graph()
        logger.info("LangGraph Math Agent initialized successfully.")
    except Exception as e:
        logger.error(f"FATAL: Failed to build LangGraph. Error: {e}", exc_info=True)


# --- API Endpoints ---
@app.get("/")
async def root():
    return {
        "message": "Math Routing Agent API",
        "version": "1.0.0",
        "status": "running"
    }

@app.get("/health")
async def health_check():
    return {"status": "healthy" if math_agent_graph else "degraded (Agent offline)"}

@app.post("/query", response_model=MathResponse)
async def process_math_query(query: MathQuery):
    if not math_agent_graph:
        raise HTTPException(status_code=503, detail="Agent service is unavailable. Check API keys and server logs.")

    query_id = f"query_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}"
    
    # 1. Prepare Initial State
    initial_state = AgentState(
        question=query.question, 
        guardrail_flags={}, 
        route_decision="", 
        context=[], 
        solution_steps=[], 
        confidence_score=0.0
    )

    # 2. Run the LangGraph Agent
    try:
        final_state = None
        for step in math_agent_graph.stream(initial_state):
            final_state = step
        
        # NOTE: final_state is a dictionary {NODE_NAME: STATE_DICT}. We extract the last one.
        final_state = list(final_state.values())[0]

    except Exception as e:
        logger.error(f"LangGraph execution failed: {e}")
        raise HTTPException(status_code=500, detail=f"Agent workflow failed during execution: {e}")

    # 3. Process Final State and Determine Source
    
    final_route = final_state.get("route_decision")
    confidence = final_state.get("confidence_score", 0.0)

    # A. Check if the query was BLOCKED by the input guardrail
    if final_route == "BLOCKED":
        logger.warning(f"Query blocked: {query.question}")
        raise HTTPException(
            status_code=403, 
            detail="Query blocked by AI Gateway: Content is not math-related or contains PII/harmful content."
        )

    # B. Check if the query was routed to Human-in-the-Loop (HITL)
    if final_route == "HITL":
        source = "Human Review Required"
        final_answer = "This is a novel or complex question. A human expert will review and provide the solution shortly."
        steps = []
    
    # C. Successful generation (Final state reached)
    elif final_route == "FINAL": 
        # FIX for source labeling: Determine source based on the content type in context
        context_start = final_state.get('context', [''])[0]
        
        if context_start.startswith("KB"):
            source = "Knowledge Base"
        elif context_start.startswith("Web"):
            source = "Web/MCP Search"
        else:
             # Fallback for general reasoning generation (if we implement that later)
             source = "Generated (Fallback)"

        final_answer = "Solution generated successfully."
        steps = [StepByStepSolution(**step) for step in final_state.get("solution_steps", [])]

    else:
        # Fallback for unexpected termination
        source = "Unknown"
        final_answer = "Agent completed in an unexpected state."
        steps = []


    # 4. Structure the final response
    response_data = MathResponse(
        query_id=query_id,
        question=final_state["question"],
        source=source,
        steps=steps,
        final_answer=final_answer,
        confidence_score=confidence,
        timestamp=datetime.now().isoformat(),
        guardrail_flags=final_state.get("guardrail_flags", {})
    )

    return response_data

@app.get("/examples")
async def get_example_questions():
    return {
        "knowledge_base_questions": [
            "What is the derivative of x^2 + 3x + 5?",
            "Solve the quadratic equation: 2x^2 - 5x + 2 = 0"
        ]
    }

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)