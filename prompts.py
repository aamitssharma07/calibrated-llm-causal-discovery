# prompts.py
# Five prompting strategies for LLM-based causal edge classification.
# Each prompt asks: does variable A directly cause variable B?
# Output format is standardized to (Yes/No, Confidence 0-100%) across all prompts.
# References: Kiciman et al. 2023 (TMLR), Vashishtha et al. 2023 (AAAI),
#             Wei et al. 2022 (NeurIPS), Brown et al. 2020 (NeurIPS).

# ---------------------------------------------------------------------------
# Prompt 1 — Zero-shot Pairwise
# Minimal prompt: context + names only, no definitions, no examples.
# Tests raw world-knowledge of the LLM about causal relationships.
# Based on: Kiciman et al. 2023 (TMLR)
# ---------------------------------------------------------------------------

PROMPT_1_ZERO_SHOT = """Does A cause B? Answer Yes or No.
Provide your confidence (0-100%) that A directly causes B.
Context: {context}
Variable A: {var_a}
Variable B: {var_b}
Answer (Yes/No, Confidence%):"""


# ---------------------------------------------------------------------------
# Prompt 2 — Pairwise with Metadata
# Adds variable definitions to the zero-shot prompt.
# Tests whether structured variable definitions improve classification and calibration.
# Based on: Vashishtha et al. 2023 (AAAI)
# ---------------------------------------------------------------------------

PROMPT_2_PAIRWISE_METADATA = """Given variable definitions, does A cause B? Answer Yes or No.
Provide your confidence (0-100%) that A directly causes B.
Context: {context}
Variable A: {var_a}
Definition: {def_a}
Variable B: {var_b}
Definition: {def_b}
Answer (Yes/No, Confidence%):"""


# ---------------------------------------------------------------------------
# Prompt 3 — Chain-of-Thought (CoT)
# Instructs the model to reason step by step before answering.
# Separates the answer, confidence, and reasoning into distinct fields.
# Based on: Wei et al. 2022 (NeurIPS) + Lin et al. 2022
# ---------------------------------------------------------------------------

PROMPT_3_COT = """Given variable definitions, does A cause B?
Think step by step before answering.
Context: {context}
Variable A: {var_a}
Definition: {def_a}
Variable B: {var_b}
Definition: {def_b}
Answer (Yes/No):
Confidence (0-100%):
Reasoning:"""


# ---------------------------------------------------------------------------
# Prompt 4 — Few-shot (5-shot)
# Provides 5 labeled examples (3 causal, 2 non-causal) before the query.
# Tests whether in-context examples improve accuracy and calibration.
# Based on: Vashishtha et al. 2023 (AAAI) + Brown et al. 2020 (NeurIPS)
# ---------------------------------------------------------------------------

PROMPT_4_FEW_SHOT = """Does A cause B? Answer Yes or No.
Provide your confidence (0-100%) that A directly causes B.
Context: {context}

Example 1:
Variable A: Smoking (tobacco intake)
Variable B: Lung Cancer (malignant tumor)
Answer: Yes, 95%

Example 2:
Variable A: Rain (precipitation)
Variable B: Wet Roads (surface moisture)
Answer: Yes, 98%

Example 3:
Variable A: Exercise (physical activity)
Variable B: Income (earnings)
Answer: No, 90%

Example 4:
Variable A: Height (body length)
Variable B: Intelligence (cognitive ability)
Answer: No, 88%

Example 5:
Variable A: UV Radiation (sun exposure)
Variable B: Skin Cancer (malignant melanoma)
Answer: Yes, 93%

Now answer:
Variable A: {var_a}
Definition: {def_a}
Variable B: {var_b}
Definition: {def_b}
Answer (Yes/No, Confidence%):"""


# ---------------------------------------------------------------------------
# Prompt 5 — Few-shot + Chain-of-Thought (5-shot)
# Combines 5 few-shot examples with step-by-step reasoning.
# Each example includes a causal reasoning explanation.
# Tests whether combining both strategies yields the best performance.
# Based on: Wei et al. 2022 (NeurIPS) + Vashishtha et al. 2023 (AAAI)
# ---------------------------------------------------------------------------

PROMPT_5_FEW_SHOT_COT = """Given variable definitions, does A cause B? Think step by step.
Provide answer, confidence, reasoning.
Context: {context}

Example 1:
Variable A: Smoking (tobacco intake)
Variable B: Lung Cancer (malignant tumor)
Answer: Yes, 95%
Reasoning: Tobacco contains carcinogens that directly damage lung tissue leading to malignant tumor formation.

Example 2:
Variable A: Rain (precipitation)
Variable B: Wet Roads (surface moisture)
Answer: Yes, 98%
Reasoning: Rain directly causes water to accumulate on road surfaces.

Example 3:
Variable A: Exercise (physical activity)
Variable B: Income (earnings)
Answer: No, 90%
Reasoning: Physical activity level has no direct causal effect on earnings.

Example 4:
Variable A: Height (body length)
Variable B: Intelligence (cognitive ability)
Answer: No, 88%
Reasoning: Body height does not causally determine cognitive ability.

Example 5:
Variable A: UV Radiation (sun exposure)
Variable B: Skin Cancer (malignant melanoma)
Answer: Yes, 93%
Reasoning: UV radiation directly damages DNA in skin cells, triggering mutations that lead to malignant tumor formation.

Now answer:
Variable A: {var_a}
Definition: {def_a}
Variable B: {var_b}
Definition: {def_b}
Answer (Yes/No):
Confidence (0-100%):
Reasoning:"""


# ---------------------------------------------------------------------------
# Registry — used by the experiment runner to iterate over all prompts
# ---------------------------------------------------------------------------

PROMPT_REGISTRY = {
    "zero_shot":                 PROMPT_1_ZERO_SHOT,          # context + names only
    "zero_shot_metadata":        PROMPT_2_PAIRWISE_METADATA,  # context + names + definitions
    "chain_of_thought":          PROMPT_3_COT,                # context + definitions + reasoning
    "few_shot":                  PROMPT_4_FEW_SHOT,           # context + 5 examples + definitions
    "few_shot_chain_of_thought": PROMPT_5_FEW_SHOT_COT,       # context + 5 examples + definitions + reasoning
}
