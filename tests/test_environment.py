"""
Environment, hardware, and dependency smoke test for the RAG project.
"""

import sys
import os

if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        import io
        sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")


def run_smoke_test() -> None:
    """Check Python environment, CUDA GPU status, and required ML libraries."""
    print("=" * 60)
    print("ENVIRONMENT AND DEPENDENCY SMOKE TEST")
    print("=" * 60)

    print(f"[+] Python Version: {sys.version.split()[0]}")

    try:
        import torch
        print(f"[+] PyTorch Version: {torch.__version__}")
        cuda_available = torch.cuda.is_available()
        print(f"[+] CUDA Available: {cuda_available}")

        if cuda_available:
            gpu_name = torch.cuda.get_device_name(0)
            total_vram = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
            print(f"[+] GPU Name: {gpu_name}")
            print(f"[+] Total VRAM: {total_vram:.2f} GB")

            if total_vram <= 4.5:
                print("    -> GPU VRAM <= 4.5GB detected. 4-bit quantization and CPU reranker recommended.")
        else:
            print("    [!] Warning: PyTorch is running on CPU (CUDA not detected).")
    except ImportError:
        print("    [!] PyTorch is not installed.")

    print("-" * 60)
    print("[*] Checking BitsAndBytes (4-bit quantization)...")
    try:
        import bitsandbytes as bnb
        print("[+] bitsandbytes: Installed.")
    except ImportError:
        print("    [!] bitsandbytes not found.")

    print("-" * 60)
    print("[*] Checking Sentence-Transformers and FAISS...")
    try:
        import sentence_transformers
        print(f"[+] sentence-transformers: {sentence_transformers.__version__}")
    except ImportError:
        print("    [!] sentence-transformers not found.")

    try:
        import faiss
        print(f"[+] FAISS: {faiss.__version__}")
    except ImportError:
        print("    [!] faiss not found.")

    print("-" * 60)
    print("[*] Checking NLP libraries...")
    try:
        import underthesea
        print(f"[+] underthesea: {underthesea.__version__}")
    except ImportError:
        print("    [!] underthesea not found.")

    print("=" * 60)
    print("[+] ENVIRONMENT SMOKE TEST COMPLETED.")
    print("=" * 60)


if __name__ == "__main__":
    run_smoke_test()
