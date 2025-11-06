# agent/solution_generator.py - DSPy Module for Structured Output

import dspy
import logging
import json
from typing import List, Dict

logger = logging.getLogger(__name__)

# --- 1. Define the DSPy Signature (Simplified for stability) ---
MATH_SOLUTION_SIGNATURE_STRING = (
    "context, question -> solution_json"
)


# --- 2. Define the DSPy Module (Program) ---
class DSPySolutionGenerator(dspy.Module):
    def __init__(self):
        super().__init__()
        
        # FINAL FIX: The instructions string is what needs changing
        self.generate = dspy.ChainOfThought(
            MATH_SOLUTION_SIGNATURE_STRING,
            instructions="Generate a JSON object for the solution. ACT AS A PROFESSOR. The 'final_answer' MUST be the final calculated numerical result (e.g., '78.54', '25\pi', or '3'). The solution must be step-by-step and grounded in the context. The JSON must contain a field 'steps' (array of step objects) and 'final_answer' (string). The 'steps' array must strictly match the format: [{step_number (int), description (str), formula (str|null), explanation (str)}]. DO NOT output anything before or after the JSON object."
        )

    def forward(self, question, context):
        # We instruct the model to produce JSON string output
        prediction = self.generate(question=question, context=context)
        
        # We return the raw string retrieved from the model
        return prediction.solution_json


# Initialize the DSPy Generator once
DSPY_GENERATOR = DSPySolutionGenerator()


# --- 3. Integration Function (For LangGraph Node) ---
def generate_solution_live(state: dict) -> dict:
    """
    LangGraph node function to run the DSPy generation module.
    It manually parses the JSON output from DSPy to create the final state.
    """
    question = state["question"]
    context_list = state["context"]
    
    # Combine context list into a single string for DSPy input
    context = "\n---\n".join(context_list)
    
    # Determine the source label from the context
    context_start = context_list[0] if context_list else ""
    source_label = "Knowledge Base" if context_start.startswith("KB") else "Web/MCP Search"
    
    try:
        # Run the DSPy program to get structured output (as a JSON string)
        json_string_output = DSPY_GENERATOR.forward(question=question, context=context)
        
        # Manually parse the JSON output
        dspy_output = json.loads(json_string_output)

        # Update the state with parsed output
        return {
            "question": question,
            "solution_steps": dspy_output["steps"],
            "final_answer": dspy_output["final_answer"],
            "confidence_score": state.get("confidence_score", 1.0),
            "route_decision": "FINAL" 
        }

    except json.JSONDecodeError as e:
        logger.error(f"DSPy Generation JSON Parse Error: {e}")
        # Route to HITL if the LLM output is non-parseable JSON
        return {
            "question": question,
            "route_decision": "HITL",
            "final_answer": f"Generation failed (LLM output not valid JSON). Error: {e}",
            "confidence_score": 0.0
        }
    except Exception as e:
        logger.error(f"DSPy Generation Failed: {e}")
        return {
            "question": question,
            "route_decision": "HITL",
            "final_answer": f"Generation failed due to processing error: {e}",
            "confidence_score": 0.0
        }