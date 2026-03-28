from pydantic import BaseModel, Field
from typing import List, Dict, Any, Optional


class RetrievalEvaluationRequest(BaseModel):
    """Request model for retrieval evaluation"""
    query: str = Field(..., description="The original user query", min_length=1, max_length=1_000)
    # Context may be empty when we want the server to scrape BioRAGent itself.
    context: str = Field("", description="The retrieved context with chunks separated by newlines", max_length=50_000)
    rag_source: Optional[str] = Field(
        default="hybrid",
        description="Which RAG source to scrape from: 'hybrid' (local), 'bioragent', or None for manual context"
    )
    rag_index_access: Optional[Dict[str, Any]] = Field(
        default=None, 
        description="Access information for the RAG's vector database/index (e.g., API endpoint, credentials)"
    )
    k: int = Field(default=10, description="Number of top chunks to evaluate (Top-K)", ge=1, le=100)
    # Optional scored chunks from hybrid RAG – enables NDCG, MRR, Hit Rate, and context sensitivity.
    # max_length=50 caps the list at 50 chunks; each chunk's text is capped at 5 000 chars
    # inside the service before prompt interpolation (LLM10:2025).
    chunks_with_scores: Optional[List[Dict[str, Any]]] = Field(
        default=None,
        max_length=50,
        description="Ordered list of chunk dicts with 'chunk', 'combined_score', 'bm25_score', 'dense_score'"
    )
    
    class Config:
        json_schema_extra = {
            "example": {
                "query": "What is machine learning?",
                "context": "Machine learning is a subset of AI that enables systems to learn from data.\nNeural networks are a key component of deep learning.\nSupervised learning uses labeled data for training.",
                "k": 10
            }
        }


class QueryVariation(BaseModel):
    """Model for query variations"""
    original_query: str
    variations: List[str]


class GroundTruthChunk(BaseModel):
    """Model for a ground truth chunk"""
    chunk_text: str
    relevance_score: float
    source_queries: List[str]  # Which queries retrieved this chunk
    llm_verification: bool  # Whether LLM verified relevance
    verification_justification: Optional[str] = None


class RetrievalMetrics(BaseModel):
    """Model for retrieval evaluation metrics"""
    recall_at_k: float = Field(..., description="Recall@K: Proportion of relevant chunks found")
    precision_at_k: float = Field(..., description="Precision@K: Proportion of retrieved chunks that are relevant")
    k: int = Field(..., description="The K value used for evaluation")
    relevant_chunks_found: int = Field(..., description="Number of relevant chunks in top-K results")
    total_ground_truth_chunks: int = Field(..., description="Total relevant chunks in ground truth collection")
    total_retrieved_chunks: int = Field(..., description="Total chunks retrieved by original query")
    # Score-based metrics (populated when chunks_with_scores are provided)
    ndcg_at_k: Optional[float] = Field(None, description="NDCG@K: Normalised Discounted Cumulative Gain")
    mrr: Optional[float] = Field(None, description="MRR: Mean Reciprocal Rank of first relevant chunk")
    hit_rate: Optional[float] = Field(None, description="Hit Rate: 1 if any relevant chunk in top-K, else 0")
    # LLM-as-a-judge context quality
    context_sensitivity_score: Optional[float] = Field(None, description="LLM judge score (0-1) of how well context covers the query")
    context_sensitivity_justification: Optional[str] = Field(None, description="LLM judge explanation for context sensitivity score")
    # Multi-judge context sensitivity (when Groq secondary judge is available)
    groq_context_sensitivity_score: Optional[float] = Field(None, description="Groq secondary judge score (0-1)")
    groq_context_sensitivity_justification: Optional[str] = Field(None, description="Groq secondary judge justification")
    consensus_context_sensitivity_score: Optional[float] = Field(None, description="Average of all judge scores")
    context_sensitivity_judges_used: Optional[List[str]] = Field(None, description="List of judge names used")
    context_sensitivity_agreement: Optional[float] = Field(None, description="Agreement score between judges (0-1)")


class RetrievalEvaluationResponse(BaseModel):
    """Response model for retrieval evaluation"""
    status: str
    metrics: Optional[RetrievalMetrics] = None
    query_variations: Optional[QueryVariation] = None
    ground_truth_collection: Optional[List[GroundTruthChunk]] = None
    retrieved_chunks_analysis: Optional[List[Dict[str, Any]]] = None
    error: Optional[str] = None
    processing_details: Optional[Dict[str, Any]] = None
