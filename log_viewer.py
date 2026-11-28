"""
Real-time log viewer utility monitoring RAG pipeline debug outputs.
Equivalent to `tail -f` for tracking pipeline step execution.
"""

import os
import sys
import time
import glob
import argparse


def find_latest_log(log_dir: str = "logs") -> str | None:
    """Find the most recent log file in the logs directory."""
    pattern = os.path.join(log_dir, "rag_debug_*.txt")
    files = sorted(glob.glob(pattern))
    return files[-1] if files else None


def tail_file(filepath: str, poll_interval: float = 0.3) -> None:
    """Follow and print file additions continuously."""
    if sys.platform == "win32":
        try:
            sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass

    print("=" * 70)
    print("  RAG PIPELINE - DEBUG TERMINAL")
    print(f"  Monitoring file: {filepath}")
    print("  Press Ctrl+C to exit")
    print("=" * 70)
    print()

    with open(filepath, "r", encoding="utf-8", errors="replace") as f:
        f.seek(0, 2)
        while True:
            line = f.readline()
            if line:
                print(line, end="", flush=True)
            else:
                time.sleep(poll_interval)


def wait_for_log(log_dir: str = "logs", timeout: float = 30.0) -> str | None:
    """Poll until a log file appears in the logs directory."""
    print(f"[*] Waiting for log file in '{log_dir}'...")
    deadline = time.time() + timeout
    while time.time() < deadline:
        path = find_latest_log(log_dir)
        if path:
            return path
        time.sleep(0.5)
    return None


def main():
    parser = argparse.ArgumentParser(description="RAG Pipeline Debug Log Viewer")
    parser.add_argument("--log-dir", default="logs", help="Directory containing log files")
    parser.add_argument("--file", default=None, help="Explicit log file path to follow")
    args = parser.parse_args()

    if args.file and os.path.exists(args.file):
        log_path = args.file
    else:
        log_path = find_latest_log(args.log_dir)
        if not log_path:
            log_path = wait_for_log(args.log_dir)

    if not log_path:
        print("[!] No log file found. Please run app.py or run_query.py first.")
        sys.exit(1)

    try:
        tail_file(log_path)
    except KeyboardInterrupt:
        print("\n[*] Debug terminal closed.")


if __name__ == "__main__":
    main()
