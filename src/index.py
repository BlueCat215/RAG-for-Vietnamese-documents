"""FAISS vector index management and semantic dense search module."""

import os
import gc
import json
from typing import List, Dict, Any
import faiss
import numpy as np
import torch
from sentence_transformers import SentenceTransformer


class VectorIndex:
    """Manages dense vector embeddings, FAISS IndexFlatIP storage, and cosine similarity search."""

    def __init__(self, model_name: str = "AITeamVN/Vietnamese_Embedding", device: str = "cuda"):
        self.model_name = model_name
        self.device = device if torch.cuda.is_available() and device == "cuda" else "cpu"
        self.index = None
        self.chunks: List[Dict[str, Any]] = []

    def build_index(
        self,
        chunks: List[Dict[str, Any]],
        batch_size: int = 16,
        output_dir: str = "data/index",
        max_seq_length: int = 512,
    ) -> None:
        """Encode text chunks with SentenceTransformer and build an inner-product FAISS index."""
        self.chunks = chunks
        texts = [c["text"] for c in chunks]

        print(f"[*] Loading embedding model: {self.model_name} on device: {self.device}...")
        model = SentenceTransformer(self.model_name, device=self.device)
        model.max_seq_length = max_seq_length

        print(
            f"[*] Computing embeddings for {len(texts)} chunks "
            f"(batch_size={batch_size}, max_seq_len={max_seq_length})..."
        )
        embeddings = model.encode(
            texts,
            batch_size=batch_size,
            show_progress_bar=True,
            normalize_embeddings=True,
            convert_to_numpy=True,
        )

        dim = embeddings.shape[1]
        print(f"[*] Initializing FAISS IndexFlatIP (vector dim: {dim})...")
        self.index = faiss.IndexFlatIP(dim)
        self.index.add(embeddings.astype(np.float32))

        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        print("[+] Released embedding model from memory after indexing.")

        self.save(output_dir)

    def save(self, output_dir: str) -> None:
        """Persist FAISS index binary and chunk metadata JSON to disk."""
        os.makedirs(output_dir, exist_ok=True)
        index_file = os.path.join(output_dir, "faiss.index")
        meta_file = os.path.join(output_dir, "chunks_metadata.json")

        print(f"[*] Saving FAISS index to: {index_file}...")
        faiss.write_index(self.index, index_file)

        print(f"[*] Saving metadata ({len(self.chunks)} chunks) to: {meta_file}...")
        with open(meta_file, "w", encoding="utf-8") as f:
            json.dump(self.chunks, f, ensure_ascii=False, indent=2)

        print("[+] Index and metadata successfully saved.")

    def load(self, index_dir: str) -> None:
        """Load FAISS index and chunk metadata from disk."""
        index_file = os.path.join(index_dir, "faiss.index")
        meta_file = os.path.join(index_dir, "chunks_metadata.json")

        if not os.path.exists(index_file) or not os.path.exists(meta_file):
            raise FileNotFoundError(
                f"Index files not found at '{index_dir}'. Please run 'python run_indexing.py' first."
            )

        self.index = faiss.read_index(index_file)
        with open(meta_file, "r", encoding="utf-8") as f:
            self.chunks = json.load(f)

    def search(
        self,
        query: str,
        encoder: SentenceTransformer,
        top_k: int = 5,
    ) -> List[Dict[str, Any]]:
        """Retrieve top-K most semantically similar chunks for a given query."""
        if self.index is None:
            raise RuntimeError("Vector index is not loaded. Call load() first.")

        q_vec = encoder.encode(
            [query],
            normalize_embeddings=True,
            convert_to_numpy=True,
        ).astype(np.float32)

        scores, indices = self.index.search(q_vec, top_k)

        results = []
        for rank, (idx, score) in enumerate(zip(indices[0], scores[0])):
            if idx == -1:
                continue
            chunk = dict(self.chunks[idx])
            chunk["score"] = float(score)
            chunk["dense_score"] = float(score)
            chunk["rank"] = rank + 1
            chunk["retriever"] = "dense"
            results.append(chunk)

        return results
