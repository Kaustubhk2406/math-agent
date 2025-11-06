# Final Project Proposal: Math Routing Agent (Agentic RAG)

**Candidate:** [Kaustubh Kadam]
**Date:** November 5, 2025
**Core Components:** LangGraph, FastAPI, FAISS, Tavily, DSPy

---

## Executive Summary

This document presents the complete implementation of a Math Routing Agent system that replicates a mathematical professor's capabilities. The system provides step-by-step solutions to mathematical questions through an intelligent routing mechanism that switches between Knowledge Base (VectorDB) and Web Search, with human-in-the-loop feedback for continuous improvement.

---

## 1. Input & Output Guardrails for Privacy

### 1.1 Approach

**Approach**: Rule-based validation with pattern matching and keyword detection

**Why This Approach**:
- **Fast and Efficient**: No external API calls required, minimal latency
- **Privacy-Focused**: All validation happens locally, no data sent to external services
- **Customizable**: Easy to add new patterns and rules for educational content
- **Cost-Effective**: No additional API costs for validation
- **Transparent**: Clear rules that can be audited and modified

### 1.2 Implementation Details

#### Input Guardrails (`agent/guardrails.py`)

**Features**:
1. **Content Category Detection**: Classifies input as Mathematics, Educational, or Other
2. **Blocked Pattern Filtering**: Blocks inappropriate content patterns
3. **Mathematical Keyword Detection**: Identifies 30+ mathematical keywords
4. **Educational Context Validation**: Checks for educational intent
5. **Input Length Validation**: Ensures minimum viable input length

**Blocked Patterns**:
- Violence, weapons, illegal content
- Adult/inappropriate content
- Hacking, exploitation content
- Gambling-related content

**Validation Process**:
```python
1. Check for blocked patterns → Reject if found
2. Validate input length → Reject if too short
3. Check for mathematical keywords → Accept if found
4. Check for educational keywords → Accept if found
5. Check if looks like math question → Accept if detected
6. Otherwise → Reject
```

#### Output Guardrails (`agent/guardrails.py`)

**Features**:
1. **Privacy Protection**: Detects and blocks PII (SSN, credit cards, emails)
2. **Content Appropriateness**: Filters inappropriate content in responses
3. **Educational Validation**: Ensures responses are educational
4. **Length Validation**: Ensures responses are helpful

**Privacy Patterns Detected**:
- Social Security Numbers (SSN): `\d{3}-\d{2}-\d{4}`
- Credit Card Numbers: `\d{4}\s?\d{4}\s?\d{4}\s?\d{4}`
- Email Addresses: `[pattern]@[domain].[extension]`

**Validation Process**:
```python
1. Check for blocked content → Reject if found
2. Check for PII patterns → Reject if found
3. Validate response length → Reject if too short
4. Check educational indicators → Accept if educational
5. Otherwise → Reject
```

### 1.3 Code Location

- **File**: `agent/guardrails.py`
- **Classes**: `InputGuardrails`, `OutputGuardrails`, `GuardrailManager`
- **Integration**: Integrated in `main.py` at `/question` endpoint

---

## 2. Knowledge Base - Dataset and Details

### 2.1 Dataset Overview

**Dataset Type**: Custom Mathematical Questions Dataset  
**Storage**: Qdrant Vector Database  
**Embedding Model**: `all-MiniLM-L6-v2` (Sentence Transformers)  
**Total Questions**: 10 sample questions

### 2.2 Dataset Details

**Topics Covered**:
- **Algebra**: Quadratic equations, systems of equations
- **Calculus**: Derivatives, integrals, limits
- **Geometry**: Area calculations
- **Linear Algebra**: Matrices, determinants
- **Probability**: Basic probability calculations
- **Logarithms**: Logarithmic calculations

**Difficulty Levels**:
- Easy: 3 questions
- Medium: 5 questions
- Hard: 2 questions

### 2.3 Sample Questions from Knowledge Base

#### Question 1: Derivative (Easy)
**Question**: "What is the derivative of x² + 3x + 5?"

**Solution Steps**:
1. Identify the function: f(x) = x² + 3x + 5
2. Apply power rule: d/dx(x²) = 2x
3. Apply constant multiple: d/dx(3x) = 3
4. Apply constant rule: d/dx(5) = 0
5. Combine: f'(x) = 2x + 3

**Topic**: Calculus  
**Difficulty**: Easy

#### Question 2: Quadratic Equation (Medium)
**Question**: "Solve the quadratic equation: x² - 5x + 6 = 0"

**Solution Steps**:
1. Identify coefficients: a=1, b=-5, c=6
2. Use quadratic formula: x = (-b ± √(b² - 4ac)) / 2a
3. Calculate discriminant: b² - 4ac = 25 - 24 = 1
4. Solve: x = (5 ± 1) / 2
5. Solutions: x₁ = 3, x₂ = 2

**Topic**: Algebra  
**Difficulty**: Medium

#### Question 3: Integral (Medium)
**Question**: "Find the integral of ∫(3x² + 2x + 1) dx"

**Solution Steps**:
1. Apply power rule for integration
2. ∫3x² dx = x³
3. ∫2x dx = x²
4. ∫1 dx = x
5. Add constant: x³ + x² + x + C

**Topic**: Calculus  
**Difficulty**: Medium

### 2.4 Dataset Storage

**File Location**: `data/sample_dataset.json`  
**Initialization Script**: `scripts/init_kb.py`  
**Vector Database**: Qdrant (local or cloud)

**To Initialize Knowledge Base**:
```bash
python scripts/init_kb.py
```

**To Add More Questions**:
```python
kb = KnowledgeBase()
kb.add_question(
    question="Your question",
    solution="Step-by-step solution",
    topic="topic_name",
    difficulty="easy|medium|hard"
)
```

---

## 3. Web Search Capabilities and MCP Setup

### 3.1 Strategy

**Approach**: Tavily API + Custom MCP (Model Context Protocol) Implementation

**Why This Approach**:
- **Tavily API**: Advanced web search with AI-powered answer extraction
- **MCP Integration**: Structured extraction of mathematical content
- **Content Validation**: Ensures mathematical accuracy
- **Fallback Mechanism**: Works even without Tavily API key

### 3.2 Web Search Implementation

#### Tavily Integration (`agent/web_search.py`)

**Features**:
- Advanced web search with mathematical context enhancement
- AI-powered answer extraction
- Raw content retrieval
- Relevance scoring

**Search Process**:
```python
1. Enhance query: "{query} mathematical solution step by step"
2. Search with Tavily API (advanced depth)
3. Extract AI answer if available
4. Extract web results with content
5. Filter for mathematical content
6. Return structured results
```

**Query Enhancement**:
- Automatically adds "mathematical solution step by step" to queries
- Ensures mathematical context in search results

#### MCP (Model Context Protocol) Setup

**Custom MCP Implementation** (`agent/web_search.py` - `MCPServer` class)

**Capabilities**:
1. **Formula Extraction**: Extracts LaTeX and mathematical formulas
2. **Step Parsing**: Identifies step-by-step solutions
3. **Definition Extraction**: Finds mathematical definitions
4. **Example Extraction**: Extracts worked examples

**MCP Extraction Methods**:
- `_extract_formulas()`: Finds LaTeX-style formulas (`$...$`)
- `_extract_steps()`: Parses numbered steps and solutions
- `_extract_definitions()`: Identifies mathematical definitions
- `_extract_examples()`: Extracts example problems

**Structured Output**:
```json
{
  "type": "mathematical_solution",
  "formulas": ["formula1", "formula2"],
  "steps": ["step1", "step2"],
  "definitions": ["def1", "def2"],
  "examples": ["example1", "example2"]
}
```

### 3.3 Sample Questions Not in Knowledge Base

#### Question 1: Complex Differential Equations
**Question**: "How to solve complex differential equations?"

**Expected Behavior**:
1. Knowledge Base search → No match (similarity < threshold)
2. Route to Web Search
3. Tavily searches for "complex differential equations mathematical solution step by step"
4. MCP extracts structured content:
   - Formulas: Differential equation patterns
   - Steps: Solution methods
   - Definitions: Types of differential equations
5. Solution Generator creates step-by-step solution
6. Return solution from web search

**Web Search Result Structure**:
```json
{
  "source": "web_search",
  "extracted_content": "...",
  "structured_content": {
    "formulas": [...],
    "steps": [...],
    "definitions": [...]
  }
}
```

#### Question 2: Ellipse Area Formula
**Question**: "What is the formula for the area of an ellipse?"

**Expected Behavior**:
1. Knowledge Base search → No match
2. Web Search → Tavily finds formula
3. MCP extracts:
   - Formula: A = πab
   - Explanation: Semi-major and semi-minor axes
4. Solution Generator creates explanation
5. Return solution

#### Question 3: Fourier Transforms
**Question**: "Explain the concept of Fourier transforms"

**Expected Behavior**:
1. Knowledge Base search → No match
2. Web Search → Tavily finds explanations
3. MCP extracts:
   - Definitions: Fourier transform definition
   - Formulas: F(ω) = ∫ f(t)e^(-iωt) dt
   - Examples: Applications
4. Solution Generator creates educational explanation
5. Return solution

### 3.4 Content Validation

**Validation Process**:
1. Check if content contains mathematical indicators
2. Verify content structure (has formulas, steps, etc.)
3. Ensure minimum length and quality
4. Filter out non-mathematical content

**Mathematical Indicators**:
- Keywords: equation, formula, solve, calculate, theorem, proof, derivative, integral
- Operators: mathematical symbols
- Structure: step-by-step format

---

## 4. Human-in-the-Loop Routing for Agentic Workflow

### 4.1 Architecture Overview

The Math Agent implements a comprehensive human-in-the-loop feedback mechanism using DSPy (Declarative Self-improving Python) for continuous learning and optimization.

### 4.2 Agentic Workflow

```
User Question
    ↓
Input Guardrails (Validation)
    ↓
Router Agent (Decision Making)
    ├─→ Knowledge Base Search (Similarity > 0.85)
    │   └─→ Solution from KB
    │
    └─→ Web Search (No KB match)
        └─→ MCP Extraction
            └─→ Solution Generation
                ↓
Output Guardrails (Validation)
                ↓
Solution to User
                ↓
User Feedback (Rating 1-5, Text, Corrections)
                ↓
Feedback Storage
                ↓
Learning Trigger (After 5+ feedbacks)
                ↓
DSPy Optimization
                ↓
Improved Solution Generator
```

### 4.3 Router Agent Implementation

**File**: `agent/router.py`

**Routing Logic**:
1. **Input Validation**: Guardrails check input
2. **Knowledge Base Search**: 
   - Similarity threshold: 0.85 (high confidence)
   - Partial match: 0.7-0.85 (moderate confidence)
   - No match: < 0.7
3. **Routing Decision**:
   - High confidence (≥0.85): Use Knowledge Base
   - Moderate confidence (0.7-0.85): Use KB with note
   - Low confidence (<0.7): Use Web Search
4. **Fallback**: Web Search if KB unavailable

**Confidence Levels**:
- **High**: Direct KB match, similarity ≥ 0.85
- **Moderate**: Partial match, similarity 0.7-0.85
- **Low**: No match, similarity < 0.7

### 4.4 Human-in-the-Loop Feedback Mechanism

#### 4.4.1 Feedback Collection

**File**: `agent/feedback.py`

**Feedback Components**:
1. **Rating**: 1-5 scale (required)
2. **Feedback Text**: User's comments (required)
3. **Corrections**: Specific corrections if any (optional)
4. **Timestamp**: Automatic timestamp
5. **Question & Solution**: Original question and generated solution

**Storage**:
- File: `data/feedback.json`
- Format: JSON array of feedback objects
- Persistence: Automatic save after each feedback

#### 4.4.2 DSPy-Based Learning

**Implementation**:
- **Library**: DSPy (Declarative Self-improving Python)
- **Model**: GPT-4 via OpenAI
- **Optimizer**: MIPRO (Minimum Inference Prompt Optimization)
- **Signature**: ChainOfThought("question -> solution")

**Learning Process**:
1. **Feedback Collection**: Store user feedback
2. **Trigger Condition**: After 5+ feedbacks collected
3. **Training Data Creation**:
   - Positive examples: Rating ≥ 4
   - Negative examples: Rating ≤ 2
4. **DSPy Optimization**:
   - Create training examples from positive feedback
   - Analyze negative feedback for common issues
   - Optimize solution generator using MIPRO
5. **Model Update**: Update solution generator with optimized prompts
6. **Continuous Improvement**: Future solutions improve automatically

**Optimization Details**:
```python
# DSPy Configuration
lm = dspy.LM(model="gpt-4", api_key=openai_api_key)
dspy.configure(lm=lm)

# Solution Generator Signature
generate_solution = dspy.ChainOfThought("question -> solution")

# Optimizer
optimizer = dspy.MIPRO(
    metric=evaluate_solution,
    num_candidates=10,
    init_temperature=1.0
)

# Optimize
optimized = optimizer.compile(
    student=generate_solution,
    trainset=training_examples
)
```

#### 4.4.3 Feedback Analysis

**Positive Feedback Analysis**:
- Ratings ≥ 4 are used as training examples
- Solutions are optimized to match positive patterns
- Common successful patterns are identified

**Negative Feedback Analysis**:
- Ratings ≤ 2 are analyzed for common issues
- Issues identified: unclear, confusing, wrong, incomplete, too complex, too simple
- Patterns are used to improve future solutions

**Metrics**:
- Total feedback count
- Average rating
- Positive feedback percentage (rating ≥ 4)
- Negative feedback percentage (rating ≤ 2)
- Common issues identified

### 4.5 Workflow Details

#### Step 1: User Submits Question
- Question validated by Input Guardrails
- If rejected, user gets error message

#### Step 2: Router Decision
- Router Agent searches Knowledge Base
- If match found (similarity ≥ 0.85): Use KB
- If no match: Route to Web Search

#### Step 3: Solution Generation
- Solution Generator creates step-by-step solution
- Uses KB solution or Web Search content
- Output validated by Output Guardrails

#### Step 4: Solution Delivery
- User receives solution
- Solution displayed with steps
- Feedback form available

#### Step 5: User Feedback
- User rates solution (1-5)
- User provides feedback text
- User can provide corrections
- Feedback stored in `data/feedback.json`

#### Step 6: Learning Trigger
- After 5+ feedbacks collected
- System triggers learning process
- DSPy optimizes solution generator
- Future solutions improve

#### Step 7: Continuous Improvement
- Each feedback improves the system
- Solution quality improves over time
- System adapts to user preferences

### 4.6 API Endpoints

**Feedback Endpoint**: `POST /feedback`
```json
{
  "question": "Original question",
  "solution": "Generated solution",
  "rating": 5,
  "feedback": "Great explanation!",
  "corrections": null
}
```

**Feedback Stats**: `GET /feedback/stats`
```json
{
  "total_feedback": 10,
  "average_rating": 4.2,
  "positive_feedback": 7,
  "negative_feedback": 1,
  "neutral_feedback": 2
}
```

---

## 5. JEE Bench Benchmark Results

### 5.1 Benchmark Implementation

**File**: `agent/benchmark.py`  
**Script**: `scripts/run_benchmark.py`

**Capabilities**:
- Loads JEE Bench dataset
- Evaluates questions against Knowledge Base
- Tests Web Search routing
- Evaluates solution correctness
- Generates performance metrics

### 5.2 Evaluation Metrics

**Metrics Collected**:
1. **Routing Statistics**:
   - Knowledge Base matches
   - Web Search usage
   - Rejection rate
   - Error rate

2. **Correctness Metrics**:
   - Number match (expected numbers in solution)
   - Keyword matches
   - Similarity score
   - Overall correctness

3. **Performance Metrics**:
   - Total questions evaluated
   - Success rate
   - Average confidence score
   - Accuracy percentage

### 5.3 Sample JEE Bench Dataset

**File**: `data/jee_bench.json`

**Sample Questions**:
1. "Find the value of ∫₀^π sin²(x) dx" → Answer: π/2
2. "If A is a 3×3 matrix with determinant 5, what is the determinant of 2A?" → Answer: 40
3. "Solve the differential equation: dy/dx = y/x, given y(1) = 2" → Answer: y = 2x

### 5.4 Running Benchmark

**Command**:
```bash
python scripts/run_benchmark.py
```

**Output**:
- Results saved to: `results/benchmark_results.json`
- Statistics printed to console
- Accuracy calculated

**Note**: Full JEE Bench dataset evaluation requires:
- Qdrant running (Knowledge Base)
- OpenAI API key (Solution Generation)
- Tavily API key (Web Search)

---

## 6. System Architecture

### 6.1 Component Diagram

```
┌─────────────┐
│   React     │
│  Frontend   │
└──────┬──────┘
       │
       ▼
┌─────────────┐
│   FastAPI   │
│   Backend   │
└──────┬──────┘
       │
       ├──► Input Guardrails ──┐
       │                        │
       ├──► Router Agent ──────┼──► Knowledge Base (Qdrant)
       │                        │
       │                        └──► Web Search (Tavily + MCP)
       │
       ├──► Solution Generator
       │
       ├──► Output Guardrails
       │
       └──► Feedback Agent (DSPy)
```

### 6.2 Technology Stack

**Backend**:
- FastAPI (Python web framework)
- Qdrant (Vector database)
- Sentence Transformers (Embeddings)
- OpenAI (GPT-4 for solution generation)
- Tavily (Web search)
- DSPy (Feedback learning)

**Frontend**:
- React (UI framework)
- Axios (HTTP client)

**Infrastructure**:
- Docker (for Qdrant, optional)
- Qdrant Cloud (alternative to Docker)

---

## 7. Deliverables Checklist

### ✅ Completed Deliverables

1. **✅ Source Code**:
   - All Python modules implemented
   - FastAPI application complete
   - React frontend complete
   - Configuration files included

2. **✅ FastAPI Application**:
   - All endpoints implemented
   - API documentation available
   - Error handling complete
   - CORS configured

3. **✅ React Application**:
   - User interface complete
   - Question submission working
   - Solution display working
   - Feedback form implemented

4. **✅ Documentation**:
   - README.md with setup instructions
   - Final Proposal document (this document)
   - Code comments and docstrings
   - Setup guides

5. **✅ Configuration Files**:
   - requirements.txt
   - .env.example
   - package.json
   - All configuration files

### ⚠️ Pending Deliverables

1. **⚠️ PDF File**: 
   - Final Proposal document created (this markdown)
   - **Action Required**: Convert to PDF
   - Command: Use markdown to PDF converter or export from markdown viewer

2. **⚠️ Demo Video**:
   - **Action Required**: Record video showing:
     - Architecture flowchart
     - System running
     - Example questions and solutions
     - Feedback mechanism
     - API documentation

3. **⚠️ JEE Bench Results**:
   - Benchmark script implemented
   - **Action Required**: Run with full JEE Bench dataset
   - Results will be saved to `results/benchmark_results.json`

---

## 8. Testing and Validation

### 8.1 Test Questions

**Knowledge Base Questions** (Should route to KB):
1. "What is the derivative of x² + 3x + 5?"
2. "Solve the quadratic equation: x² - 5x + 6 = 0"
3. "Find the integral of ∫(3x² + 2x + 1) dx"

**Web Search Questions** (Should route to Web Search):
1. "How to solve complex differential equations?"
2. "What is the formula for the area of an ellipse?"
3. "Explain the concept of Fourier transforms"

### 8.2 System Validation

**Validation Checklist**:
- ✅ Input guardrails reject inappropriate content
- ✅ Output guardrails filter PII
- ✅ Router correctly routes to KB or Web Search
- ✅ Solutions are generated correctly
- ✅ Feedback is collected and stored
- ✅ DSPy learning triggers after 5+ feedbacks
- ✅ Frontend displays solutions correctly
- ✅ API endpoints work correctly

---

## 9. Conclusion

The Math Routing Agent successfully implements:
- ✅ Comprehensive Input/Output guardrails for privacy
- ✅ Knowledge Base with 10 mathematical questions
- ✅ Web Search with MCP integration
- ✅ Human-in-the-loop feedback mechanism with DSPy
- ✅ Intelligent routing between KB and Web Search
- ✅ FastAPI backend with full API
- ✅ React frontend with user interface
- ✅ Benchmark support for JEE Bench

**Next Steps**:
1. Convert Final Proposal to PDF
2. Record demo video
3. Run full JEE Bench evaluation
4. Deploy to production (optional)

---

## 10. References

- **DSPy**: https://github.com/stanfordnlp/dspy
- **Qdrant**: https://qdrant.tech/
- **Tavily**: https://tavily.com/
- **FastAPI**: https://fastapi.tiangolo.com/
- **React**: https://react.dev/
- **OpenAI**: https://platform.openai.com/

---

**End of Final Proposal**

