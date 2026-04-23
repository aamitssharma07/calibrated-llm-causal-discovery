# models.py
# Registry of all HuggingFace models used in the causal discovery experiment.
# Models are grouped by size (small ≤ 8B, large ≥ 27B) and span 5 model families:
# Google (Gemma), Meta (Llama), Alibaba (Qwen), Mistral (Mixtral/Ministral), DeepSeek (R1 Distill).
# This diversity avoids single-company bias and covers dense, MoE, and reasoning-optimized architectures.

# ---------------------------------------------------------------------------
# Small Models (≤ 8B parameters) — 7 models
# ---------------------------------------------------------------------------

SMALL_MODELS = [
    # --- Alibaba / Qwen family ---
    {
        "name": "Qwen3-4B-Instruct",
        "hf_id": "Qwen/Qwen3-4B",          # update if HF repo name differs
        "family": "Qwen",
        "size_b": 4,
        "architecture": "dense",
    },
    {
        "name": "Qwen3-8B-Instruct",
        "hf_id": "Qwen/Qwen3-8B",
        "family": "Qwen",
        "size_b": 8,
        "architecture": "dense",
    },

    # --- Google / Gemma family ---
    {
        "name": "Gemma-4-E4B-IT",
        "hf_id": "google/gemma-4-e4b-it",   # update if HF repo name differs
        "family": "Gemma",
        "size_b": 4,                         # effective 4B after quantization/distill
        "architecture": "dense",
    },

    # --- Meta / Llama family ---
    {
        "name": "Llama-3.1-8B-Instruct",
        "hf_id": "meta-llama/Llama-3.1-8B-Instruct",
        "family": "Llama",
        "size_b": 8,
        "architecture": "dense",
    },

    # --- Mistral family ---
    {
        "name": "Ministral-8B-Instruct-2410",
        "hf_id": "mistralai/Ministral-8B-Instruct-2410",
        "family": "Mistral",
        "size_b": 8,
        "architecture": "dense",
    },

    # --- DeepSeek / R1 Distill family (reasoning-optimized) ---
    {
        "name": "DeepSeek-R1-Distill-Qwen-7B",
        "hf_id": "deepseek-ai/DeepSeek-R1-Distill-Qwen-7B",
        "family": "DeepSeek",
        "size_b": 7,
        "architecture": "dense",
    },
    {
        "name": "DeepSeek-R1-Distill-Llama-8B",
        "hf_id": "deepseek-ai/DeepSeek-R1-Distill-Llama-8B",
        "family": "DeepSeek",
        "size_b": 8,
        "architecture": "dense",
    },
]

# ---------------------------------------------------------------------------
# Large Models (≥ 27B parameters) — 5 models
# ---------------------------------------------------------------------------

LARGE_MODELS = [
    # --- Alibaba / Qwen family ---
    {
        "name": "Qwen3-32B-Instruct",
        "hf_id": "Qwen/Qwen3-32B",
        "family": "Qwen",
        "size_b": 32,
        "architecture": "dense",
    },

    # --- Google / Gemma family ---
    {
        "name": "Gemma-4-31B-IT",
        "hf_id": "google/gemma-4-31b-it",   # update if HF repo name differs
        "family": "Gemma",
        "size_b": 31,
        "architecture": "dense",
    },

    # --- DeepSeek / R1 Distill family (reasoning-optimized) ---
    {
        "name": "DeepSeek-R1-Distill-Qwen-32B",
        "hf_id": "deepseek-ai/DeepSeek-R1-Distill-Qwen-32B",
        "family": "DeepSeek",
        "size_b": 32,
        "architecture": "dense",
    },

    # --- Mistral family / MoE ---
    {
        "name": "Mixtral-8x7B-Instruct",
        "hf_id": "mistralai/Mixtral-8x7B-Instruct-v0.1",
        "family": "Mistral",
        "size_b": 56,   # total params; ~13B active per token (MoE)
        "architecture": "MoE",
    },

    # --- Meta / Llama family ---
    {
        "name": "Llama-3.3-70B-Instruct",
        "hf_id": "meta-llama/Llama-3.3-70B-Instruct",
        "family": "Llama",
        "size_b": 70,
        "architecture": "dense",
    },
]

# ---------------------------------------------------------------------------
# Combined registry (used by experiment runner)
# ---------------------------------------------------------------------------

ALL_MODELS = SMALL_MODELS + LARGE_MODELS

# Quick lookup by short name
MODEL_REGISTRY = {m["name"]: m for m in ALL_MODELS}
