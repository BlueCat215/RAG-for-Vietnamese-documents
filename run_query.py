"""
Interactive command-line interface for querying the RAG pipeline with multi-turn context support.
"""

import sys
import io
import re
import os

if sys.platform == "win32":
    try:
        sys.stdin.reconfigure(encoding="utf-8", errors="replace")
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        sys.stdin = io.TextIOWrapper(sys.stdin.buffer, encoding="utf-8", errors="replace")
        sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))

from src.pipeline import RAGPipeline
from src import logger as rag_logger


def annotate_answer(answer_text: str, sources: list) -> str:
    """Append inline citation metadata (article, page, document) to answer text."""
    if not sources:
        return answer_text

    cmap = {}
    for s in sources:
        cid = s.get("citation_id")
        if cid is None:
            continue
        doc = s.get("doc_id", "Document").replace(
            ".txt", "").replace(".docx", "").replace(".doc", "").replace(".pdf", "")
        clause = s.get("clause", "")
        heading = s.get("heading", "")
        p_start = s.get("page_start", 1)
        p_end = s.get("page_end", p_start)
        page_str = f"p. {p_start}" if p_start == p_end else f"p. {p_start}-{p_end}"

        loc_items = []
        if clause:
            loc_items.append(clause)
        elif heading:
            loc_items.append(heading)
        loc_items.append(page_str)
        loc_items.append(f"doc: {doc}")

        cmap[cid] = f"[{cid}: {' | '.join(loc_items)}]"

    def replacer(m):
        n = int(m.group(1))
        if n in cmap:
            return f" [{cmap[n]}]"
        return m.group(0)

    annotated = re.sub(r"\[(\d+)\]", replacer, answer_text)
    if not re.search(r"\[\d+\]", answer_text) and sources:
        refs = [cmap[s["citation_id"]] for s in sources[:3] if s.get("citation_id") in cmap]
        if refs:
            annotated += "\n\n(Căn cứ tham chiếu: " + " • ".join(refs) + ")"

    return annotated


def main():
    """Main CLI interaction loop."""
    rag_logger.setup_logger(log_dir="logs")
    print("=" * 60)
    print("VIETNAMESE UNIVERSITY REGULATIONS QA SYSTEM (CLI TEST)")
    print("Multi-turn conversation memory enabled.")
    print("=" * 60)

    pipeline = RAGPipeline(config_path="config/config.yaml")
    try:
        pipeline.initialize()
    except Exception as e:
        print(f"[!] Pipeline initialization error: {e}")
        print("    Did you run 'python run_indexing.py' to generate index files?")
        return

    print("\n[+] Ready! Enter your question (or 'q' to quit, 'clear' to reset dialogue):")
    print("-" * 60)

    chat_history = []

    while True:
        try:
            query = input("\n[Question]: ").strip()
            if not query:
                continue

            if not sys.stdin.isatty():
                print(query)

            if query.lower() in ["q", "exit", "quit"]:
                print("Exiting.")
                break

            if query.lower() in ["clear", "reset"]:
                chat_history = []
                print("[+] Conversation history cleared.")
                continue

            print("[*] Retrieving context and generating response...")
            res = pipeline.query(
                query,
                method="hybrid",
                top_k=5,
                use_rerank=True,
                chat_history=chat_history,
            )

            print("\n[Assistant]:")
            display_text = annotate_answer(res["answer"], res.get("sources", []))
            print(display_text)

            lat = res["latency_ms"]
            print(
                f"\nLatency: {lat.get('total_ms', 0):.0f}ms "
                f"(Retrieve: {lat.get('retrieve_ms', 0):.0f}ms, "
                f"Rerank: {lat.get('rerank_ms', 0):.0f}ms, "
                f"LLM: {lat.get('generate_ms', 0):.0f}ms)"
            )

            if res.get("sources"):
                print("\nCited Sources:")
                for s in res["sources"]:
                    loc = s.get("clause") or s.get("heading") or ""
                    print(
                        f"  [{s['citation_id']}] {s['doc_id']} - {loc} "
                        f"(Page {s.get('page_start', 1)}, Score: {s.get('score', 0):.3f})"
                    )
            elif res.get("refused"):
                print(f"  Refusal reason: {res.get('refusal_reason', 'Insufficient context')}")

            chat_history.append({"role": "user", "content": query})
            chat_history.append({"role": "assistant", "content": res["answer"]})
            print("-" * 60)

        except (KeyboardInterrupt, EOFError):
            print("\nExited.")
            break
        except Exception as e:
            print(f"[!] An error occurred during query processing: {e}")


if __name__ == "__main__":
    main()
