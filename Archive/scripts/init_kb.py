# scripts/init_kb.py - Initializes the FAISS Knowledge Base

import os
import logging
from typing import List, Dict, Any
from tqdm import tqdm
import sys
# Adjust path to allow imports from 'agent' folder
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

# Import KB class from our new file (agent/knowledge_base.py)
from agent.knowledge_base import KnowledgeBase 

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# --- Sample Math Data (MOCKING the MATH Dataset for the KB) ---
MATH_DATA: List[Dict[str, Any]] = [
    {
        "question": "What is the integral of x^2 + 2x?",
        "solution": "The integral of x^n is x^(n+1)/(n+1) + C. Therefore, the solution is x^3/3 + x^2 + C.",
        "topic": "Calculus", "difficulty": "Medium"
    },
    {
        "question": "Solve the quadratic equation: 2x^2 + 5x - 3 = 0.",
        "solution": "Using the quadratic formula, the solutions are x = 1/2 and x = -3.",
        "topic": "Algebra", "difficulty": "Medium"
    },
    {
        "question": "What is the area of a circle with radius r=5?",
        "solution": "The area formula for a circle is A = πr^2. The area is 25π.",
        "topic": "Geometry", "difficulty": "Easy"
    },
    {
        "question": "Find the derivative of 5x^3 - 4x + 10.",
        "solution": "Use the power rule d/dx(x^n) = nx^(n-1). The derivative is 15x^2 - 4.",
        "topic": "Calculus", "difficulty": "Easy"
    },
    {
        "question": "What is the value of log₂ 8?",
        "solution": "Since 2³ = 8, the value of log₂ 8 is 3.",
        "topic": "Algebra", "difficulty": "Easy"
    },
]

def initialize_knowledge_base():
    """
    Initializes the FAISS index by generating embeddings and storing them locally.
    """
    print("--- Starting FAISS Knowledge Base Initialization ---")
    
    # Check for local index before initialization
    if os.path.exists("./faiss_index/index.faiss"):
        logger.info("FAISS index already exists. Skipping data loading.")
        return

    try:
        # Load the KB manager (this loads the SentenceTransformer model)
        kb_manager = KnowledgeBase()
        
        # Add documents to the index
        print(f"Indexing {len(MATH_DATA)} sample math problems...")
        for doc in tqdm(MATH_DATA):
            kb_manager.add_document(doc)

        logger.info("All documents loaded successfully.")
        
        # --- Verification Test ---
        test_query = "Find the area for a radius of 5."
        results = kb_manager.retrieve_context(test_query, top_k=1)
        
        # FAISS gives distance score: lower is better (closer to 0 is high similarity)
        if results and results[0]['score'] < 0.4:
            logger.info("KB Retrieval Test Successful!")
            logger.info(f"Top Result Score (Distance): {results[0]['score']:.4f}")
        else:
            logger.warning("KB Retrieval Test Failed or score too low.")

    except Exception as e:
        logger.error(f"FATAL: Failed to initialize FAISS KB. Error: {e}")
        # Re-raise the error to halt the process if critical setup fails
        raise

if __name__ == "__main__":
    initialize_knowledge_base()