"""
Document chunking package for Vietnamese legal and regulatory texts.

Exposes:
- chunk_structural: Hierarchical structural chunking (S3 - primary strategy)
- chunk_fixed_size: Fixed token sliding window chunking (S1 - baseline)
- chunk_recursive: Recursive delimiter-based chunking (S2)
- save_chunks_to_jsonl: Utility to serialize chunk collections to JSONL
"""

import os
import json
from typing import List, Dict, Any

from src.chunking.fixed import chunk_fixed_size
from src.chunking.recursive import chunk_recursive
from src.chunking.structural import chunk_structural
from src.chunking.utils import (
    normalize_legal_text,
    estimate_token_count,
    get_page_number,
    make_chunk,
)


def save_chunks_to_jsonl(chunks: List[Dict[str, Any]], output_path: str) -> None:
    """Serialize chunk records to a JSONL file, creating parent directories if needed."""
    parent_dir = os.path.dirname(output_path)
    if parent_dir:
        os.makedirs(parent_dir, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        for c in chunks:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")


__all__ = [
    "chunk_structural",
    "chunk_fixed_size",
    "chunk_recursive",
    "save_chunks_to_jsonl",
    "normalize_legal_text",
    "estimate_token_count",
    "get_page_number",
    "make_chunk",
]
