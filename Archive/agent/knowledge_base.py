# agent/knowledge_base.py - FAISS Implementation
import os
import logging
from typing import List, Dict, Any
from dotenv import load_dotenv
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document

load_dotenv()
logger = logging.getLogger(__name__)

# --- Configuration ---
EMBEDDING_MODEL_NAME = os.getenv("EMBEDDING_MODEL_NAME", "all-MiniLM-L6-v2")
INDEX_PATH = "./faiss_index"
KB_SCORE_THRESHOLD = 0.85 # Minimum score for a document to be considered a KB_HIT

# --- Core KB Class ---
class KnowledgeBase:
    """Manages connection and operations for the FAISS VectorDB."""
    
    def __init__(self):
        # We use LangChain's standard embeddings wrapper
        self.embeddings = HuggingFaceEmbeddings(
            model_name=EMBEDDING_MODEL_NAME,
            model_kwargs={'device': 'cpu'},
            encode_kwargs={'normalize_embeddings': False}
        )
        self.db = None
        
        # Load index from disk if it exists
        if os.path.exists(INDEX_PATH):
            self.db = FAISS.load_local(
                folder_path=INDEX_PATH, 
                embeddings=self.embeddings,
                allow_dangerous_deserialization=True # Required for FAISS >= 2.0
            )
        else:
            # If no index exists, we initialize an empty one (will be populated by init_kb.py)
            logger.warning("FAISS index not found. Run scripts/init_kb.py to populate.")
            self.db = FAISS.from_texts(["Initial load"], self.embeddings)
            
    def add_document(self, doc: Dict[str, Any]):
        """Adds a single document to the KB and saves the index."""
        # Content used for embedding
        content = f"Question: {doc['question']}. Solution: {doc['solution']}"
        
        # Metadata payload
        metadata = {
            "question": doc["question"],
            "solution": doc["solution"],
            "topic": doc.get("topic", "math"),
            "difficulty": doc.get("difficulty", "medium")
        }
        
        # Add the document to the vector store
        new_doc = Document(page_content=content, metadata=metadata)
        
        # If DB is empty, initialize it with the first document
        if not self.db.index:
             self.db = FAISS.from_documents([new_doc], self.embeddings)
        else:
             self.db.add_documents([new_doc])
             
        # Save the updated index locally
        self.db.save_local(folder_path=INDEX_PATH)

    def retrieve_context(self, query: str, top_k: int = 1) -> List[Dict[str, Any]]:
        """Performs vector similarity search and returns documents and score."""
        if not self.db or not self.db.index:
            logger.warning("KB not initialized. Returning empty context.")
            return []

        # Use similarity search to find relevant documents
        # result is a list of tuples (Document, score)
        results_with_scores = self.db.similarity_search_with_score(query, k=top_k)
        
        results = []
        for doc, score in results_with_scores:
            results.append({
                # Context is labeled 'KB Context' for easy source identification in router.py
                "context": f"KB Context: {doc.metadata['solution']}",
                "score": score,
                "question": doc.metadata['question']
            })
            
        return results

# --- Integration Function (For LangGraph Node) ---
# This function replaces the mock KB function in agent/router.py
def check_knowledge_base_live(state: dict) -> dict:
    """
    LangGraph node function to perform live FAISS search.
    Routes based on similarity score threshold.
    """
    question = state["question"]
    
    # Initialize KB manager (loads index if it exists)
    try:
        kb = KnowledgeBase() 
        
        # Retrieve top 1 result
        results = kb.retrieve_context(question, top_k=1)
    except Exception as e:
        logger.error(f"FAISS Retrieval Error: {e}. Falling back to web search.")
        return {**state, "route_decision": "WEB_SEARCH", "kb_error": True}


    similarity_score = 0.0
    context = []
    
    if results:
        similarity_score = results[0]['score']
        context = [results[0]['context']]
        
        # NOTE on FAISS/Cosine Score: 
        # FAISS typically returns a score where lower is better (closer to 0 is higher similarity).
        # We invert the check for demonstration purposes or adjust the score logic.
        # Let's adjust the threshold check to represent high similarity (low score).
        # Assuming normalized scores: threshold < 0.2 means a strong match.
        
        # Convert distance score to 0-1 similarity score (closer to 1 is better)
        # This is a simplification; we'll treat a score <= 0.35 as a strong hit.
        
        if similarity_score <= 0.70:
            route = "KB_HIT"
        else:
            route = "WEB_SEARCH"

    else:
        route = "WEB_SEARCH"

    print(f"--- KB Check LIVE (FAISS): Score={similarity_score:.4f}, Route={route} ---")

    return {
        "question": question, 
        "context": context,
        "route_decision": route,
        "confidence_score": similarity_score # Note: This is the distance score (lower is better)
    }