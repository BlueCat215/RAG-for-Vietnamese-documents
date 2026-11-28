"""
Quantitative generation evaluation module.
Evaluates answer accuracy (token F1), lexical faithfulness, citation precision,
and out-of-domain refusal rate across baselines B0, B1, B2, and B3.
"""

import os
import sys
import re
import time
import argparse
from typing import List, Dict, Any
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.pipeline import RAGPipeline
from src.utils import load_config, load_jsonl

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


def normalize_vietnamese_text(text: str) -> List[str]:
    """Tokenize and normalize text for F1 overlap evaluation."""
    text = text.lower().strip()
    text = re.sub(r"[^\w\s]", " ", text)
    return [t for t in text.split() if len(t) > 1]


def compute_token_f1(prediction: str, ground_truth: str) -> float:
    """Compute token-level F1 overlap score between predicted answer and reference answer."""
    pred_tokens = normalize_vietnamese_text(prediction)
    gt_tokens = normalize_vietnamese_text(ground_truth)

    if not pred_tokens or not gt_tokens:
        return 0.0

    common = set(pred_tokens) & set(gt_tokens)
    if not common:
        return 0.0

    precision = len(common) / len(set(pred_tokens))
    recall = len(common) / len(set(gt_tokens))
    if precision + recall == 0:
        return 0.0
    return 2.0 * (precision * recall) / (precision + recall)


def compute_groundedness(prediction: str, contexts: List[Dict[str, Any]]) -> float:
    """Calculate lexical faithfulness ratio of answer tokens present in retrieved contexts."""
    if not contexts:
        return 0.0

    context_text = " ".join([c.get("text", "") for c in contexts]).lower()
    pred_tokens = normalize_vietnamese_text(prediction)
    if not pred_tokens:
        return 0.0

    hits = sum(1 for t in set(pred_tokens) if t in context_text)
    return hits / len(set(pred_tokens))


def check_is_refused(text: str) -> bool:
    """Check if model response indicates a refusal to answer out-of-domain questions."""
    refusal_keywords = [
        "không tìm thấy thông tin",
        "tài liệu không đề cập",
        "tài liệu không cung cấp",
        "không có thông tin này",
        "không có thông tin trong tài liệu",
    ]
    t = text.lower()
    return any(k in t for k in refusal_keywords) and len(text.strip()) < 200


def run_generation_evaluation(
    split: str = "dev",
    max_samples: int = None,
    config_path: str = "config/config.yaml",
) -> None:
    """Run generation benchmark across baselines B0, B1, B2, and proposed pipeline B3."""
    qa_file = f"data/qa/{split}.jsonl"
    print("=" * 70)
    print(f"GENERATION STAGE QUANTITATIVE BENCHMARK (SPLIT: {split.upper()})")
    print("=" * 70)

    qa_data = load_jsonl(qa_file)
    if not qa_data:
        print(f"[!] QA dataset file not found: {qa_file}")
        return

    if max_samples and max_samples < len(qa_data):
        ans_list = [s for s in qa_data if s.get("answerable", True)]
        unans_list = [s for s in qa_data if not s.get("answerable", True)]
        ratio = len(unans_list) / len(qa_data) if qa_data else 0.2
        n_unans = max(1, int(round(max_samples * ratio)))
        n_ans = max_samples - n_unans
        qa_data = ans_list[:n_ans] + unans_list[:n_unans]
        print(
            f"[*] Stratified sample: evaluating {len(qa_data)} queries "
            f"({len(ans_list[:n_ans])} answerable, {len(unans_list[:n_unans])} unanswerable)."
        )
    else:
        ans_cnt = sum(1 for s in qa_data if s.get("answerable", True))
        unans_cnt = len(qa_data) - ans_cnt
        print(
            f"[*] Full evaluation: {len(qa_data)} queries "
            f"({ans_cnt} answerable, {unans_cnt} unanswerable)."
        )

    pipeline = RAGPipeline(config_path=config_path)
    pipeline.initialize(preload_llm=True)

    experiments = [
        {"name": "B0: No-Retrieval (LLM thuần)", "method": "no_retrieval", "use_rerank": False},
        {"name": "B1: BM25 -> LLM", "method": "bm25", "use_rerank": False},
        {"name": "B2: Dense -> LLM", "method": "dense", "use_rerank": False},
        {"name": "B3: Hybrid + Reranker (Đề xuất)", "method": "hybrid", "use_rerank": True},
    ]

    all_predictions = []
    summary_records = []

    for exp in experiments:
        exp_name = exp["name"]
        method = exp["method"]
        use_rerank = exp["use_rerank"]
        print(f"\n[*] Running experiment: {exp_name}...")

        f1_scores = []
        groundedness_scores = []
        citation_flags = []
        refusal_true_positives = []
        over_refusal_flags = []
        latencies = []

        for sample in qa_data:
            qid = sample["qid"]
            question = sample["question"]
            ground_truth = sample["answer"]
            answerable = sample.get("answerable", True)

            res = pipeline.query(
                question=question,
                method=method,
                top_k=4,
                use_rerank=use_rerank,
            )

            answer = res.get("answer", "")
            contexts = res.get("contexts", [])
            lat = res.get("latency_ms", {}).get("total_ms", 0.0)
            latencies.append(lat)

            is_refused = res.get("refused", False) or check_is_refused(answer)

            if not answerable:
                refusal_true_positives.append(1.0 if is_refused else 0.0)
                f1 = 1.0 if is_refused else 0.0
                g_score = 1.0 if is_refused else 0.0
                has_cite = False
                is_over_refusal = False
            else:
                if is_refused:
                    is_over_refusal = True
                    over_refusal_flags.append(1.0)
                    f1 = 0.0
                    g_score = 0.0
                    has_cite = False
                else:
                    is_over_refusal = False
                    over_refusal_flags.append(0.0)
                    f1 = compute_token_f1(answer, ground_truth)
                    g_score = compute_groundedness(answer, contexts) if contexts else 0.0
                    has_cite = bool(re.search(r"\[\d+\]", answer))

                f1_scores.append(f1)
                groundedness_scores.append(g_score)
                citation_flags.append(1.0 if has_cite else 0.0)

            all_predictions.append({
                "split": split,
                "method": exp_name,
                "qid": qid,
                "question": question,
                "answerable": answerable,
                "ground_truth": ground_truth,
                "generated_answer": answer,
                "is_refused": is_refused,
                "over_refused": is_over_refusal,
                "f1_score": round(f1, 4),
                "groundedness": round(g_score, 4),
                "has_citation": has_cite,
                "latency_ms": round(lat, 1),
            })

        avg_f1 = np.mean(f1_scores) * 100 if f1_scores else 0.0
        avg_groundedness = np.mean(groundedness_scores) * 100 if groundedness_scores else 0.0
        citation_rate = np.mean(citation_flags) * 100 if citation_flags else 0.0
        refusal_acc = np.mean(refusal_true_positives) * 100 if refusal_true_positives else 0.0
        over_refusal_rate = np.mean(over_refusal_flags) * 100 if over_refusal_flags else 0.0
        avg_lat = np.mean(latencies) if latencies else 0.0

        summary_records.append({
            "Method": exp_name,
            "Accuracy F1 (%)": round(avg_f1, 2),
            "Faithfulness (%)": round(avg_groundedness, 2),
            "Citation Rate (%)": round(citation_rate, 2),
            "Refusal Acc (%)": round(refusal_acc, 2),
            "Over-Refusal (%)": round(over_refusal_rate, 2),
            "Avg Latency (ms)": round(avg_lat, 1),
        })

        print(
            f"    -> F1: {avg_f1:.1f}% | Faithfulness: {avg_groundedness:.1f}% | "
            f"Refusal Acc: {refusal_acc:.1f}% | Over-Refusal: {over_refusal_rate:.1f}%"
        )

    os.makedirs("results", exist_ok=True)
    pred_df = pd.DataFrame(all_predictions)
    pred_path = f"results/generation_predictions_{split}.csv"
    pred_df.to_csv(pred_path, index=False, encoding="utf-8-sig")
    print(f"\n[+] Saved sample predictions to: {pred_path}")

    summary_df = pd.DataFrame(summary_records)
    summary_path = f"results/generation_summary_{split}.csv"
    summary_df.to_csv(summary_path, index=False, encoding="utf-8-sig")
    print(f"[+] Saved ablation summary table to: {summary_path}")

    print("\n" + "=" * 70)
    print("GENERATION ABLATION SUMMARY TABLE:")
    print("=" * 70)
    print(summary_df.to_string(index=False))
    print("=" * 70)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate RAG generation stage performance.")
    parser.add_argument(
        "--split",
        type=str,
        default="dev",
        choices=["dev", "test"],
        help="Evaluation dataset split ('dev' or 'test')",
    )
    parser.add_argument(
        "--samples",
        type=int,
        default=None,
        help="Number of query samples to evaluate (default: all)",
    )
    parser.add_argument(
        "--config",
        type=str,
        default="config/config.yaml",
        help="Path to YAML configuration file",
    )
    args = parser.parse_args()

    run_generation_evaluation(
        split=args.split,
        max_samples=args.samples,
        config_path=args.config,
    )
