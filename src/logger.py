"""Centralized logging module for the RAG pipeline."""

import os
import sys
import logging
from datetime import datetime
from typing import List, Dict, Any, Optional

_rag_logger: Optional[logging.Logger] = None
_log_file_path: Optional[str] = None


def setup_logger(log_dir: str = "logs", log_to_console: bool = False) -> logging.Logger:
    """Initialize file logger and optional console stream handler."""
    global _rag_logger, _log_file_path

    if _rag_logger is not None:
        return _rag_logger

    os.makedirs(log_dir, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    _log_file_path = os.path.join(log_dir, f"rag_debug_{timestamp}.txt")

    logger = logging.getLogger("rag_pipeline")
    logger.setLevel(logging.DEBUG)
    logger.propagate = False

    fmt = logging.Formatter(
        fmt="%(asctime)s | %(levelname)-5s | %(message)s",
        datefmt="%H:%M:%S",
    )

    fh = logging.FileHandler(_log_file_path, encoding="utf-8")
    fh.setLevel(logging.DEBUG)
    fh.setFormatter(fmt)
    logger.addHandler(fh)

    if log_to_console:
        sh = logging.StreamHandler(sys.stderr)
        sh.setLevel(logging.DEBUG)
        sh.setFormatter(fmt)
        logger.addHandler(sh)

    _rag_logger = logger
    logger.info(f"Logger initialized. Output log file: {_log_file_path}")
    return logger


def get_logger() -> logging.Logger:
    """Retrieve existing logger or initialize a new one if not configured."""
    if _rag_logger is None:
        return setup_logger()
    return _rag_logger


def get_log_file_path() -> Optional[str]:
    """Return the active log file path."""
    return _log_file_path


def log_step(step: int, title: str, data: Any = None):
    """Log an execution step with optional payload data."""
    logger = get_logger()
    sep = "─" * 60
    logger.debug(f"\n{sep}")
    logger.debug(f"[STEP {step}] {title}")
    if data is not None:
        if isinstance(data, str):
            logger.debug(data)
        elif isinstance(data, list):
            for i, item in enumerate(data):
                logger.debug(f"  [{i+1}] {item}")
        elif isinstance(data, dict):
            for k, v in data.items():
                logger.debug(f"  {k}: {v}")
        else:
            logger.debug(str(data))


def log_query_start(query: str, method: str, top_k: int, use_rerank: bool):
    """Log query metadata at the start of pipeline execution."""
    logger = get_logger()
    sep = "=" * 60
    logger.info(f"\n{sep}")
    logger.info(f"NEW QUERY: {query!r}")
    logger.info(f"Config: method={method}, top_k={top_k}, use_rerank={use_rerank}")
    logger.info(sep)


def log_bm25_results(candidates: List[Dict[str, Any]]):
    """Log BM25 candidate retrieval results."""
    logger = get_logger()
    logger.debug(f"[BM25] Retrieved {len(candidates)} candidates:")
    for c in candidates:
        logger.debug(
            f"  Rank {c.get('rank','-')} | score={c.get('bm25_score', c.get('score',0)):.4f} "
            f"| {c.get('doc_id','')} / {c.get('heading','')[:60]}"
        )


def log_dense_results(candidates: List[Dict[str, Any]]):
    """Log dense vector search results."""
    logger = get_logger()
    logger.debug(f"[Dense] Retrieved {len(candidates)} candidates:")
    for c in candidates:
        logger.debug(
            f"  Rank {c.get('rank','-')} | score={c.get('dense_score', c.get('score',0)):.4f} "
            f"| {c.get('doc_id','')} / {c.get('heading','')[:60]}"
        )


def log_hybrid_results(candidates: List[Dict[str, Any]]):
    """Log hybrid RRF merged candidates."""
    logger = get_logger()
    logger.debug(f"[Hybrid RRF] Fused {len(candidates)} candidates:")
    for c in candidates:
        logger.debug(
            f"  Rank {c.get('rank','-')} | rrf={c.get('score',0):.6f} "
            f"| dense={c.get('dense_score',0):.4f} | bm25={c.get('bm25_score',0):.4f} "
            f"| {c.get('doc_id','')} / {c.get('heading','')[:50]}"
        )


def log_rerank_results(candidates: List[Dict[str, Any]]):
    """Log reranker final ranked chunks."""
    logger = get_logger()
    logger.debug(f"[Reranker] Final reranked {len(candidates)} chunks:")
    for c in candidates:
        logger.debug(
            f"  Rank {c.get('rank','-')} | soft={c.get('rerank_score',0):.4f} "
            f"| raw={c.get('rerank_raw',0):.4f} | dense={c.get('dense_score',0):.4f} "
            f"| {c.get('doc_id','')} / {c.get('heading','')[:50]}"
        )


def log_refusal_check(max_score: float, threshold: float, refused: bool):
    """Log refusal gate decision."""
    logger = get_logger()
    status = "REFUSED (out-of-domain)" if refused else "ACCEPTED"
    logger.debug(f"[Refusal Gate] max_score={max_score:.4f}, threshold={threshold:.4f} -> {status}")


def log_prompt(prompt: str, token_estimate: int):
    """Log LLM prompt preview."""
    logger = get_logger()
    logger.debug(f"[Prompt -> LLM] ~{token_estimate} chars")
    preview = prompt[:500].replace("\n", " ") + ("..." if len(prompt) > 500 else "")
    logger.debug(f"  Preview: {preview}")


def log_llm_output(raw: str, cleaned: str, citations: List[int], hallucinated: List[int]):
    """Log generated LLM output and citation parsing metrics."""
    logger = get_logger()
    raw_preview = raw[:300].replace("\n", " ")
    logger.debug(f"[LLM Output Raw] ({len(raw)} chars): {raw_preview}...")
    logger.debug(f"[LLM Output Cleaned] ({len(cleaned)} chars)")
    logger.debug(f"[Citations] Valid: {citations} | Hallucinated: {hallucinated}")


def log_latency(timings: Dict[str, float]):
    """Log step-by-step latency metrics in milliseconds."""
    logger = get_logger()
    logger.info(
        f"[Latency] retrieve={timings.get('retrieve_ms',0):.0f}ms | "
        f"rerank={timings.get('rerank_ms',0):.0f}ms | "
        f"generate={timings.get('generate_ms',0):.0f}ms | "
        f"total={timings.get('total_ms',0):.0f}ms"
    )
