"""General input/output and configuration loading utilities."""

import os
import json
from typing import Dict, Any, List
import yaml


def load_config(config_path: str = "config/config.yaml") -> Dict[str, Any]:
    """Load configuration dictionary from a YAML file."""
    if not os.path.exists(config_path):
        raise FileNotFoundError(f"Configuration file not found: {config_path}")
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_jsonl(file_path: str) -> List[Dict[str, Any]]:
    """Load and parse records from a JSON Lines (JSONL) file."""
    if not os.path.exists(file_path):
        return []
    data = []
    with open(file_path, "r", encoding="utf-8") as f:
        for line in f:
            stripped = line.strip()
            if stripped:
                data.append(json.loads(stripped))
    return data
