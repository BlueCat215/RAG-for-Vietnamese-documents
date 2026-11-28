"""
Offline indexing execution script:
Extracts documents (PDF/DOCX/DOC/TXT), cleans text, runs structural chunking,
computes vector embeddings, and builds FAISS index.
"""

import os
import sys
import glob
import time

if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
if sys.stderr.encoding and sys.stderr.encoding.lower() != "utf-8":
    try:
        sys.stderr.reconfigure(encoding="utf-8")
    except Exception:
        pass

sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))

from src.utils import load_config
from src.extract import extract_document
from src.chunking import chunk_structural, save_chunks_to_jsonl
from src.index import VectorIndex


def run_pipeline_indexing(config_path: str = "config/config.yaml") -> None:
    """Execute complete ingestion pipeline: extract -> clean -> chunk -> index."""
    cfg = load_config(config_path)
    raw_dir = cfg["paths"]["raw_dir"]
    processed_dir = cfg["paths"]["processed_dir"]
    index_dir = cfg["paths"]["index_dir"]
    emb_cfg = cfg["models"]["embedding"]
    chunk_cfg = cfg["chunking"]

    os.makedirs(processed_dir, exist_ok=True)
    os.makedirs(index_dir, exist_ok=True)

    print("=" * 60)
    print("STEP 1: DOCUMENT EXTRACTION AND TEXT CLEANING")
    print("=" * 60)

    supported_exts = ["*.pdf", "*.docx", "*.doc", "*.txt"]
    file_paths = []
    for ext in supported_exts:
        file_paths.extend(glob.glob(os.path.join(raw_dir, ext)))

    filtered_paths = []
    for fp in file_paths:
        base, ext = os.path.splitext(fp)
        if ext.lower() == ".doc" and (os.path.exists(base + ".docx") or (base + ".docx") in file_paths):
            continue
        filtered_paths.append(fp)
    file_paths = sorted(list(set(filtered_paths)))

    if not file_paths:
        print(f"[!] Error: No documents found in '{raw_dir}'!")
        print("    Please place .pdf, .docx, .doc, or .txt files into data/raw/ before running.")
        return

    print(f"[*] Found {len(file_paths)} valid documents. Beginning extraction...")
    all_pages_data = []

    for fpath in file_paths:
        fname = os.path.basename(fpath)
        print(f"  -> Extracting: {fname}...")
        try:
            pages = extract_document(fpath)
            all_pages_data.extend(pages)
            print(f"     [+] Extracted {len(pages)} pages/blocks.")
        except Exception as e:
            print(f"     [!] Error processing {fname}: {e}")

    print("\n" + "=" * 60)
    print("STEP 2: STRUCTURAL CHUNKING")
    print("=" * 60)
    t0 = time.time()
    chunks = chunk_structural(
        all_pages_data,
        max_tokens=chunk_cfg.get("max_tokens", 512),
    )
    print(f"[+] Created {len(chunks)} chunks total (Elapsed: {time.time() - t0:.2f}s).")

    chunks_output_path = os.path.join(processed_dir, "chunks_structural.jsonl")
    save_chunks_to_jsonl(chunks, chunks_output_path)
    print(f"[+] Serialized chunks to: {chunks_output_path}")

    print("\n" + "=" * 60)
    print("STEP 3: COMPUTING EMBEDDINGS AND BUILDING FAISS INDEX")
    print("=" * 60)
    idx = VectorIndex(
        model_name=emb_cfg["name"],
        device=emb_cfg.get("device", "cuda"),
    )
    idx.build_index(
        chunks=chunks,
        batch_size=emb_cfg.get("batch_size", 8),
        output_dir=index_dir,
    )

    print("\n" + "=" * 60)
    print("INDEXING COMPLETED SUCCESSFULLY!")
    print(f"Artifacts ready at: {index_dir}")
    print("=" * 60)


if __name__ == "__main__":
    run_pipeline_indexing()
