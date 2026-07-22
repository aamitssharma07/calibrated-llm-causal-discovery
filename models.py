# models.py
# Registry of all HuggingFace models used in the causal discovery experiment.
# Models are grouped by size and span multiple model families:
# Google (Gemma), Meta (Llama), Alibaba (Qwen), Mistral (Mixtral/Ministral),
# and Microsoft (Phi).
# This diversity avoids single-company bias and covers dense and MoE architectures.

# ---------------------------------------------------------------------------
# Small Models (≤ 8B parameters) — 6 models
# ---------------------------------------------------------------------------

SMALL_MODELS = [
    # --- Alibaba / Qwen family ---
    {"name": "Qwen3-4B-Instruct",              "hf_id": "Qwen/Qwen3-4B",                              "family": "Qwen",     "size_b": 4,  "architecture": "Dense"},           # Dense
    {"name": "Qwen3-8B-Instruct",              "hf_id": "Qwen/Qwen3-8B",                              "family": "Qwen",     "size_b": 8,  "architecture": "Dense"},           # Dense

    # --- Google / Gemma family ---
    {"name": "Gemma-4-E4B-IT",                 "hf_id": "google/gemma-4-e4b-it",                      "family": "Gemma",    "size_b": 4,  "architecture": "Dense"},           # Dense

    # --- Meta / Llama family ---
    {"name": "Llama-3.1-8B-Instruct",          "hf_id": "meta-llama/Llama-3.1-8B-Instruct",           "family": "Llama",    "size_b": 8,  "architecture": "Dense"},           # Dense

    # --- Mistral family ---
    {"name": "Ministral-8B-Instruct-2410",     "hf_id": "mistralai/Ministral-8B-Instruct-2410",        "family": "Mistral",  "size_b": 8,  "architecture": "Dense"},           # Dense

    # --- Microsoft / Phi family ---
    {"name": "Phi-4-Mini-Instruct",            "hf_id": "microsoft/Phi-4-mini-instruct",              "family": "Phi",      "size_b": 3.8, "architecture": "Dense"},           # Dense
]

# ---------------------------------------------------------------------------
# Mid/Large Models (> 8B parameters) — 6 models
# ---------------------------------------------------------------------------

LARGE_MODELS = [
    # --- Microsoft / Phi family ---
    {
        "name": "Phi-4",
        "hf_id": "microsoft/phi-4",
        "family": "Phi",
        "size_b": 14,
        "architecture": "dense",
    },

    # --- Alibaba / Qwen family ---
    {
        "name": "Qwen3-32B-Instruct",
        "hf_id": "Qwen/Qwen3-32B",
        "family": "Qwen",
        "size_b": 32,
        "architecture": "dense",
    },
    {
        "name": "Qwen2.5-72B-Instruct",
        "hf_id": "Qwen/Qwen2.5-72B-Instruct",
        "family": "Qwen",
        "size_b": 72,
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
        "name": "Llama-3.1-70B-Instruct",
        "hf_id": "meta-llama/Llama-3.1-70B-Instruct",
        "family": "Llama",
        "size_b": 70,
        "architecture": "dense",
    },
    {
        "name": "Llama-3.3-70B-Instruct",
        "hf_id": "meta-llama/Llama-3.3-70B-Instruct",
        "family": "Llama",
        "size_b": 70,
        "architecture": "dense",
    },
]

# ---------------------------------------------------------------------------
# External judge models
# Not part of the reported evaluated model set; used only for auxiliary
# semantic matching in contamination checks when selected in config.yaml.
# ---------------------------------------------------------------------------

JUDGE_MODELS = [
    {
        "name": "DeepSeek-R1-Distill-Llama-8B",
        "hf_id": "deepseek-ai/DeepSeek-R1-Distill-Llama-8B",
        "family": "DeepSeek",
        "size_b": 8,
        "architecture": "dense",
    },
]

# ---------------------------------------------------------------------------
# Combined registry (used by experiment runner)
# ---------------------------------------------------------------------------

ALL_MODELS = SMALL_MODELS + LARGE_MODELS + JUDGE_MODELS

# Quick lookup by short name
MODEL_REGISTRY = {m["name"]: m for m in ALL_MODELS}
