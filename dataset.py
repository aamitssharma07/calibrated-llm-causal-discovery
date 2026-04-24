# dataset.py
# Handles loading dataset JSON files and generating all ordered variable pairs.

import json
import re
import itertools
from pathlib import Path


def _clean_context(text: str) -> str:
    """Remove Bayesian Network references so the LLM is not biased by knowing the model type."""
    # When sentence starts with "Bayesian Network..." add article "A"
    text = re.sub(r'^(bayesian networks?\b)', r'A system', text, flags=re.IGNORECASE)
    text = re.sub(r'\bbayesian networks?\b', 'system', text, flags=re.IGNORECASE)
    text = re.sub(r'\bBNs?\b', 'system', text)
    return text.strip()


def load_dataset(path: str) -> dict:
    with open(path, "r") as f:
        return json.load(f)


def get_all_pairs(dataset: dict) -> list[dict]:
    """
    Generate all ordered (A, B) pairs from dataset nodes where A != B.
    Ground truth: 1 if [A, B] is a causal edge in structure, else 0.
    """
    nodes   = dataset["short2clear_nodes_dict"]   # {short_name: definition}
    context = _clean_context(dataset.get("BN_IDEA_EXPLANATION", "").strip())
    edges   = set(tuple(e) for e in dataset.get("structure", []))

    pairs = []
    for var_a, var_b in itertools.permutations(nodes.keys(), 2):
        pairs.append({
            "var_a":        var_a,
            "def_a":        nodes[var_a],
            "var_b":        var_b,
            "def_b":        nodes[var_b],
            "context":      context,
            "ground_truth": 1 if (var_a, var_b) in edges else 0,
        })
    return pairs


def dataset_name(path: str) -> str:
    return Path(path).stem
