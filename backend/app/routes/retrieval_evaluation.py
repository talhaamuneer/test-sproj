from fastapi import APIRouter, HTTPException, status, Request
from app.schemas.retrieval_evaluation import (
    RetrievalEvaluationRequest, 
    RetrievalEvaluationResponse
)
from app.services.retrieval_evaluation_service import retrieval_evaluation_service
from app.services.local_rag_service import local_rag_service
from app.middleware.rate_limiter import limiter
import logging
from pydantic import BaseModel
from app.schemas.retrieval_evaluation import QueryVariation
from fastapi.responses import StreamingResponse
import json
import asyncio
from app.utils.helpers import simple_retrieve, dedupe_preserve_order, heuristic_verify_chunk
from app.scripts.bioragent_answers import scrape_answer
from app.scripts.hybrid_rag_client import get_hybrid_rag_chunks, get_hybrid_rag_answer, scrape_hybrid_rag_queries
from app.scripts import bioragent_scrape

logger = logging.getLogger(__name__)

router = APIRouter()


@router.post(
    "/evaluate-retrieval",
    response_model=RetrievalEvaluationResponse,
    summary="Evaluate RAG Retrieval Quality",
    description="""
    Evaluates the retrieval quality of a RAG system using pseudo-ground truth methodology.
    
    Process:
    1. Generate 10-15 query variations using LLM
    2. Build pseudo-ground truth collection from retrieved chunks
    3. Verify chunk relevance using LLM-as-a-judge
    4. Calculate Recall@K and Precision@K metrics
    
    Metrics:
    - Recall@K: Proportion of relevant information captured
    - Precision@K: Proportion of retrieved chunks that are relevant
    """
)
@limiter.limit("100/minute")
async def evaluate_retrieval(
    request: Request,
    evaluation_request: RetrievalEvaluationRequest
) -> RetrievalEvaluationResponse:
    """
    Evaluate retrieval quality of RAG system
    
    Args:
        request: FastAPI request object (for rate limiting)
        evaluation_request: Retrieval evaluation parameters
        
    Returns:
        RetrievalEvaluationResponse with metrics and analysis
    """
    try:
        logger.info(f"Received retrieval evaluation request for query: {evaluation_request.query[:50]}...")
        
        # Validate input
        if not evaluation_request.query.strip():
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Query cannot be empty"
            )
        
        if not evaluation_request.context.strip():
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Context cannot be empty"
            )
        
        # Perform evaluation
        result = await retrieval_evaluation_service.evaluate_retrieval(evaluation_request)
        
        if result.status == "error":
            logger.error(f"Retrieval evaluation failed: {result.error}")
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail=f"Evaluation failed: {result.error}"
            )
        
        logger.info(f"Retrieval evaluation completed successfully")
        return result
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Unexpected error in retrieval evaluation endpoint: {str(e)}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"An unexpected error occurred: {str(e)}"
        )



class QueryExpansionRequest(BaseModel):
    query: str
    # `count` is number of variations to generate (excluding the original)
    count: int = 4


@router.post(
    "/generate-variations",
    response_model=QueryVariation,
    summary="Generate query variations using LLM",
)
@limiter.limit("60/minute")
async def generate_variations(request: Request, payload: QueryExpansionRequest):
    """Generate query variations (returns up to `count` variations including original)."""
    try:
        if not payload.query or not payload.query.strip():
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Query cannot be empty")

        # Use the existing service method to generate variations
        generated = await retrieval_evaluation_service._generate_query_variations(payload.query)

        # Build final list: include original as the first element, then trim to requested count+1
        final_variations = [generated.original_query] + generated.variations
        # Keep original + `count` variations
        final_variations = final_variations[: (1 + max(0, payload.count)) ]

        return QueryVariation(original_query=payload.query, variations=final_variations)

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error generating query variations: {e}", exc_info=True)
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=str(e))



@router.post(
    "/run-benchmark",
    summary="Run full retrieval benchmark and stream progress",
)
@limiter.limit("30/minute")
async def run_benchmark(request: Request, evaluation_request: RetrievalEvaluationRequest):
    """Run full retrieval-accuracy algorithm and stream progress back as SSE.

    Uses simple heuristics for retrieval and verification (no LLM judge).
    Expects `evaluation_request.context` to contain candidate chunks separated by newlines.
    """
    async def event_stream():
        try:
            # Step 0: validate
            q = evaluation_request.query.strip()
            if not q:
                yield f"data: {json.dumps({'step':'error','message':'Query cannot be empty'})}\n\n"
                return

            yield f"data: {json.dumps({'step':'start','message':'Starting benchmark'})}\n\n"
            await asyncio.sleep(0.05)

            # Step 1: generate variations
            yield f"data: {json.dumps({'step':'variations_start','message':'Generating query variations (LLM)'} )}\n\n"
            variations_obj = await retrieval_evaluation_service._generate_query_variations(q)
            variations = [variations_obj.original_query] + variations_obj.variations
            # limit to original + requested (default count enforced elsewhere)
            variations = variations[:5]
            yield f"data: {json.dumps({'step':'variations_done','message':'Variations generated','count':len(variations)})}\n\n"
            await asyncio.sleep(0.05)

            # Step 2: retrieve for each variation either via provided context or BioRAGent
            yield f"data: {json.dumps({'step':'retrieval_start','message':'Running retrieval for each variation'})}\n\n"
            provided_raw = (evaluation_request.context or "").strip()
            all_found = []
            per_variation_found = {}

            if provided_raw:
                # use provided chunks
                provided = [c.strip() for c in provided_raw.split('\n') if c.strip()]
                for i, var in enumerate(variations, 1):
                    found = simple_retrieve(provided, var, top_k=50)
                    per_variation_found[var] = found
                    all_found.extend(found)
                    yield f"data: {json.dumps({'step':'retrieval_progress','message':f'Processed variation {i}/{len(variations)}','found_for_variation':len(found)})}\n\n"
                    await asyncio.sleep(0.02)
            else:
                # call appropriate scraper based on rag_source
                rag_source = evaluation_request.rag_source or "hybrid"
                
                # Determine which scraper to use
                if rag_source == "bioragent":
                    scrape_msg = "No context provided; retrieving via BioRAGent for each variation"
                    is_local_rag = False
                elif rag_source == "hybrid":
                    scrape_msg = "No context provided; retrieving via Hybrid RAG for each variation"
                    is_local_rag = False
                else:
                    # Treat as local RAG ID
                    rag_config = local_rag_service.get_local_rag(rag_source)
                    if not rag_config:
                        err_msg = f'Local RAG "{rag_source}" not found'
                        yield f"data: {json.dumps({'step':'error','message': err_msg})}\n\n"
                        return
                    scrape_msg = f"No context provided; retrieving via local RAG '{rag_source}' for each variation"
                    is_local_rag = True
                
                yield f"data: {json.dumps({'step':'scrape_start','message':scrape_msg})}\n\n"
                try:
                    if rag_source == "bioragent":
                        scrape_map = bioragent_scrape.scrape_queries(variations)
                    elif rag_source == "hybrid":
                        scrape_map = scrape_hybrid_rag_queries(variations)
                    else:
                        # Local RAG
                        scrape_map = local_rag_service.scrape_local_rag_queries(rag_source, variations)
                except Exception as e:
                    logger.error(f"Scraper failed: {e}", exc_info=True)
                    yield f"data: {json.dumps({'step':'error','message':f'Scraper failed: {str(e)}'})}\n\n"
                    return

                # collect results
                for i, var in enumerate(variations, 1):
                    found = scrape_map.get(var, [])
                    per_variation_found[var] = found
                    all_found.extend(found)
                    yield f"data: {json.dumps({'step':'retrieval_progress','message':f'Scraped variation {i}/{len(variations)}','found_for_variation':len(found)})}\n\n"
                    await asyncio.sleep(0.02)

            # dedupe
            unique_chunks = dedupe_preserve_order(all_found)
            yield f"data: {json.dumps({'step':'dedupe_done','message':'Collected unique chunks','unique_count':len(unique_chunks)})}\n\n"
            await asyncio.sleep(0.05)

            # Step 3: verify with heuristic
            yield f"data: {json.dumps({'step':'verify_start','message':'Verifying candidate chunks with heuristic'})}\n\n"
            ground_truth = []
            for idx, chunk in enumerate(unique_chunks, 1):
                is_rel, justification = heuristic_verify_chunk(q, chunk)
                if is_rel:
                    ground_truth.append({
                        'chunk_text': chunk,
                        'relevance_score': 1.0,
                        'llm_verification': False,
                        'verification_justification': justification
                    })
                if idx % 10 == 0:
                    yield f"data: {json.dumps({'step':'verify_progress','message':f'Verified {idx}/{len(unique_chunks)} chunks'})}\n\n"
                    await asyncio.sleep(0.01)

            yield f"data: {json.dumps({'step':'verify_done','message':'Verification complete','ground_truth_size':len(ground_truth)})}\n\n"
            await asyncio.sleep(0.05)

            # Step 4: evaluate original query top-K
            top_k = evaluation_request.k or 10
            # determine the collection to evaluate against: use provided chunks if supplied, otherwise use the deduped scraped collection
            if provided_raw:
                collection_for_evaluation = [c.strip() for c in provided_raw.split('\n') if c.strip()]
            else:
                collection_for_evaluation = unique_chunks

            original_top = simple_retrieve(collection_for_evaluation, q, top_k=top_k)
            relevant_found = sum(1 for c in original_top if any(gt['chunk_text'] == c for gt in ground_truth))
            recall = (relevant_found / len(ground_truth)) if ground_truth else 0.0
            precision = (relevant_found / len(original_top)) if original_top else 0.0

            # ── Score-based metrics (NDCG, MRR, Hit Rate) ────────────────────
            # Use chunks_with_scores when available (supplied by the hybrid RAG pre-fetch).
            # Ground-truth text set for fast lookup.
            ground_texts = {gt['chunk_text'] for gt in ground_truth}
            chunks_with_scores = evaluation_request.chunks_with_scores or []

            ndcg_val: float | None = None
            mrr_val: float | None = None
            hit_rate_val: float | None = None
            ctx_sensitivity_score: float | None = None
            ctx_sensitivity_justification: str | None = None
            groq_ctx_score: float | None = None
            groq_ctx_justification: str | None = None
            consensus_ctx_score: float | None = None
            ctx_judges_used: list | None = None
            ctx_judge_agreement: float | None = None

            if chunks_with_scores:
                # Build binary relevance list in retrieval rank order
                relevance_labels = []
                for scored_chunk in chunks_with_scores:
                    chunk_text = scored_chunk.get("chunk", "")
                    # Fuzzy match: strip & check exact, then substring
                    is_relevant = (
                        chunk_text in ground_texts
                        or any(chunk_text.strip() == gt.strip() for gt in ground_texts)
                    )
                    relevance_labels.append(1.0 if is_relevant else 0.0)

                ndcg_val = retrieval_evaluation_service.compute_ndcg(relevance_labels, top_k)
                mrr_val = retrieval_evaluation_service.compute_mrr(relevance_labels)
                hit_rate_val = retrieval_evaluation_service.compute_hit_rate(relevance_labels)

                yield f"data: {json.dumps({'step':'scoring','message':'Computing NDCG/MRR/HitRate from scored chunks'})}\n\n"
                await asyncio.sleep(0.03)

                # Context sensitivity LLM judge (multi-judge if Groq available)
                yield f"data: {json.dumps({'step':'sensitivity_start','message':'Running LLM context sensitivity judge(s)'})}\n\n"
                try:
                    multi_result = await retrieval_evaluation_service.judge_context_sensitivity_multi(q, chunks_with_scores)
                    ctx_sensitivity_score = multi_result.get("gemini_score")
                    ctx_sensitivity_justification = multi_result.get("gemini_justification")
                    groq_ctx_score = multi_result.get("groq_score")
                    groq_ctx_justification = multi_result.get("groq_justification")
                    consensus_ctx_score = multi_result.get("consensus_score")
                    ctx_judges_used = multi_result.get("judges_used")
                    ctx_judge_agreement = multi_result.get("judge_agreement")
                except Exception as e:
                    logger.warning(f"Context sensitivity judge error: {e}")
                    ctx_sensitivity_score = None
                    ctx_sensitivity_justification = None
                judges_msg = f"Context sensitivity evaluation complete ({', '.join(ctx_judges_used) if ctx_judges_used else 'gemini'})"
                yield f"data: {json.dumps({'step':'sensitivity_done','message':judges_msg})}\n\n"
                await asyncio.sleep(0.03)

            # Per-variation metrics: precision and retrieved counts
            per_variation_metrics = []
            for var in variations:
                found_list = per_variation_found.get(var, [])
                retrieved_count = len(found_list)
                relevant_in_retrieved = sum(1 for c in found_list if c in ground_texts)
                var_precision = (relevant_in_retrieved / retrieved_count) if retrieved_count > 0 else 0.0
                per_variation_metrics.append({
                    'query': var,
                    'retrieved_count': retrieved_count,
                    'relevant_in_retrieved': relevant_in_retrieved,
                    'precision': round(var_precision, 4),
                    # include the actual retrieved chunks so the frontend can display them
                    'retrieved': found_list
                })

            result = {
                'status': 'success',
                'metrics': {
                    'recall_at_k': round(recall, 4),
                    'precision_at_k': round(precision, 4),
                    'k': top_k,
                    'relevant_chunks_found': relevant_found,
                    'total_ground_truth_chunks': len(ground_truth),
                    'total_retrieved_chunks': len(original_top),
                    # Score-based metrics — present only when chunks_with_scores were supplied
                    'ndcg_at_k': ndcg_val,
                    'mrr': mrr_val,
                    'hit_rate': hit_rate_val,
                    # LLM context sensitivity
                    'context_sensitivity_score': ctx_sensitivity_score,
                    'context_sensitivity_justification': ctx_sensitivity_justification,
                    # Multi-judge context sensitivity
                    'groq_context_sensitivity_score': groq_ctx_score,
                    'groq_context_sensitivity_justification': groq_ctx_justification,
                    'consensus_context_sensitivity_score': consensus_ctx_score,
                    'context_sensitivity_judges_used': ctx_judges_used,
                    'context_sensitivity_agreement': ctx_judge_agreement,
                },
                'query_variations': variations,
                'ground_truth_collection': ground_truth,
                'retrieved_top_k': original_top,
                'per_variation_metrics': per_variation_metrics
            }

            yield f"data: {json.dumps({'step':'done','message':'Benchmark complete','result':result})}\n\n"

        except Exception as e:
            logger.error(f"Error in run_benchmark stream: {e}", exc_info=True)
            yield f"data: {json.dumps({'step':'error','message':str(e)})}\n\n"

    return StreamingResponse(event_stream(), media_type="text/event-stream")


class BioRAGentAnswerRequest(BaseModel):
    query: str


@router.post("/get-bioragent-answer")
@limiter.limit("30/minute")
async def get_bioragent_answer(request: Request, req: BioRAGentAnswerRequest):
    """Get the LLM-generated answer from BioRAGent for a query.
    
    Args:
        req: Request containing the query
        
    Returns:
        JSON with answer text or error message
    """
    try:
        if not req.query.strip():
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Query cannot be empty"
            )
        
        logger.info(f"Fetching BioRAGent answer for query: {req.query[:50]}...")
        
        # Scrape the answer from BioRAGent
        answer = await asyncio.to_thread(scrape_answer, req.query.strip())
        
        if answer is None:
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail="Failed to retrieve answer from BioRAGent. Please try again."
            )
        
        logger.info("Successfully retrieved BioRAGent answer")
        return {"status": "success", "answer": answer}
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error fetching BioRAGent answer: {str(e)}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Error fetching answer: {str(e)}"
        )


# ── Hybrid RAG Endpoints ──────────────────────────────────────────────────────

class HybridRAGRequest(BaseModel):
    query: str
    top_k: int = 5
    alpha: float = 0.6


@router.post("/get-hybrid-rag-chunks")
@limiter.limit("30/minute")
async def get_hybrid_rag_chunks_endpoint(request: Request, req: HybridRAGRequest):
    """Retrieve chunks from the local hybrid RAG API (BM25 + dense).

    Returns context string and per-chunk scores (combined, bm25, dense).
    Use the returned context with POST /api/v1/retrieval/evaluate-retrieval.
    """
    try:
        if not req.query.strip():
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Query cannot be empty"
            )

        logger.info(f"Fetching Hybrid RAG chunks for: {req.query[:50]}...")
        result = await asyncio.to_thread(
            get_hybrid_rag_chunks, req.query.strip(), req.top_k, req.alpha
        )

        if result["error"]:
            raise HTTPException(
                status_code=status.HTTP_502_BAD_GATEWAY,
                detail=result["error"]
            )

        logger.info(f"Hybrid RAG returned {len(result['chunks'])} chunks")
        return {
            "status": "success",
            "query": req.query,
            "context": result["context"],
            "chunks": result["chunks"],
        }

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error fetching Hybrid RAG chunks: {str(e)}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Error fetching Hybrid RAG chunks: {str(e)}"
        )


@router.post("/get-hybrid-rag-answer")
@limiter.limit("30/minute")
async def get_hybrid_rag_answer_endpoint(request: Request, req: HybridRAGRequest):
    """Query the local hybrid RAG end-to-end and return query, context, and answer.

    The three returned fields (query, context, llm_output) map directly to
    POST /api/v1/rag/evaluate for faithfulness evaluation.
    """
    try:
        if not req.query.strip():
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Query cannot be empty"
            )

        logger.info(f"Querying Hybrid RAG for: {req.query[:50]}...")
        result = await asyncio.to_thread(
            get_hybrid_rag_answer, req.query.strip(), req.top_k, req.alpha
        )

        if result["error"]:
            raise HTTPException(
                status_code=status.HTTP_502_BAD_GATEWAY,
                detail=result["error"]
            )

        answer = result["answer"]
        if not answer or not answer.strip():
            raise HTTPException(
                status_code=status.HTTP_502_BAD_GATEWAY,
                detail="Hybrid RAG returned an empty answer. The LLM may have blocked the response (safety filter) or the model failed. Check that your RAG's Gemini API key is valid and the document is loaded."
            )

        logger.info("Hybrid RAG answer retrieved successfully")
        return {
            "status": "success",
            # These three fields feed directly into POST /api/v1/rag/evaluate
            "query": req.query,
            "context": result["context"],
            "llm_output": answer,
            # Bonus: raw chunk scores for retrieval evaluation
            "chunks": result["chunks"],
        }

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error querying Hybrid RAG: {str(e)}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Error querying Hybrid RAG: {str(e)}"
        )


# ── Local RAG Endpoints ──────────────────────────────────────────────────────

class LocalRAGRequest(BaseModel):
    query: str
    rag_id: str
    top_k: int = 5
    alpha: float = 0.6


@router.post("/get-local-rag-chunks")
@limiter.limit("30/minute")
async def get_local_rag_chunks_endpoint(request: Request, req: LocalRAGRequest):
    """Retrieve chunks from a registered local RAG API.

    Returns context string and per-chunk data.
    Use the returned context with POST /api/v1/retrieval/evaluate-retrieval.
    """
    try:
        if not req.query.strip():
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Query cannot be empty"
            )

        if not req.rag_id.strip():
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="RAG ID cannot be empty"
            )

        logger.info(f"Fetching chunks from local RAG '{req.rag_id}' for: {req.query[:50]}...")
        result = local_rag_service.get_local_rag_chunks(
            req.rag_id, req.query.strip(), req.top_k, req.alpha
        )

        if result["error"]:
            raise HTTPException(
                status_code=status.HTTP_502_BAD_GATEWAY,
                detail=result["error"]
            )

        logger.info(f"Local RAG '{req.rag_id}' returned {len(result['chunks'])} chunks")
        return {
            "status": "success",
            "query": req.query,
            "rag_id": req.rag_id,
            "context": result["context"],
            "chunks": result["chunks"],
        }

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error fetching chunks from local RAG: {str(e)}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Error fetching chunks: {str(e)}"
        )


@router.post("/get-local-rag-answer")
@limiter.limit("30/minute")
async def get_local_rag_answer_endpoint(request: Request, req: LocalRAGRequest):
    """Query a registered local RAG end-to-end and return query, context, and answer.

    The three returned fields (query, context, llm_output) map directly to
    POST /api/v1/rag/evaluate for faithfulness evaluation.
    """
    try:
        if not req.query.strip():
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Query cannot be empty"
            )

        if not req.rag_id.strip():
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="RAG ID cannot be empty"
            )

        logger.info(f"Querying local RAG '{req.rag_id}' for: {req.query[:50]}...")
        result = local_rag_service.get_local_rag_answer(
            req.rag_id, req.query.strip(), req.top_k, req.alpha
        )

        if result["error"]:
            raise HTTPException(
                status_code=status.HTTP_502_BAD_GATEWAY,
                detail=result["error"]
            )

        answer = result["answer"]
        if not answer or not answer.strip():
            raise HTTPException(
                status_code=status.HTTP_502_BAD_GATEWAY,
                detail=f"Local RAG '{req.rag_id}' returned an empty answer."
            )

        logger.info(f"Local RAG '{req.rag_id}' answer retrieved successfully")
        return {
            "status": "success",
            "query": req.query,
            "rag_id": req.rag_id,
            "context": result["context"],
            "llm_output": answer,
            "chunks": result["chunks"],
        }

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error querying local RAG: {str(e)}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Error querying local RAG: {str(e)}"
        )
    except Exception as e:
        logger.error(f"Error fetching Hybrid RAG chunks: {str(e)}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Error fetching Hybrid RAG chunks: {str(e)}"
        )


@router.post("/get-hybrid-rag-answer")
@limiter.limit("30/minute")
async def get_hybrid_rag_answer_endpoint(request: Request, req: HybridRAGRequest):
    """Query the local hybrid RAG end-to-end and return query, context, and answer.

    The three returned fields (query, context, llm_output) map directly to
    POST /api/v1/rag/evaluate for faithfulness evaluation.
    """
    try:
        if not req.query.strip():
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Query cannot be empty"
            )

        logger.info(f"Querying Hybrid RAG for: {req.query[:50]}...")
        result = await asyncio.to_thread(
            get_hybrid_rag_answer, req.query.strip(), req.top_k, req.alpha
        )

        if result["error"]:
            raise HTTPException(
                status_code=status.HTTP_502_BAD_GATEWAY,
                detail=result["error"]
            )

        answer = result["answer"]
        if not answer or not answer.strip():
            raise HTTPException(
                status_code=status.HTTP_502_BAD_GATEWAY,
                detail="Hybrid RAG returned an empty answer. The LLM may have blocked the response (safety filter) or the model failed. Check that your RAG's Gemini API key is valid and the document is loaded."
            )

        logger.info("Hybrid RAG answer retrieved successfully")
        return {
            "status": "success",
            # These three fields feed directly into POST /api/v1/rag/evaluate
            "query": req.query,
            "context": result["context"],
            "llm_output": answer,
            # Bonus: raw chunk scores for retrieval evaluation
            "chunks": result["chunks"],
        }

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error querying Hybrid RAG: {str(e)}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Error querying Hybrid RAG: {str(e)}"
        )
