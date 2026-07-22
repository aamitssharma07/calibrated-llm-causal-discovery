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


# ---------------------------------------------------------------------------
# Memorization / contamination prompts
# ---------------------------------------------------------------------------

CONTAMINATION_NODE_RECALL_PROMPT = """Generate a list of nodes in the Bayesian Network discussed in paper "{paper}" and also available on {website}. The Bayesian Network is designed for {cg_idea}. It is related to the following areas of knowledge: {knowledge_areas}. Provide details on each node and its role within the network structure. Return JSON of form "node_name": "meaning of the node in the Bayesian Network"."""


CONTAMINATION_STRUCTURE_RECALL_PROMPT = """Previously mentioned nodes:
{generated_nodes}

Now retrieve the edges connecting the previously mentioned nodes in the Bayesian Network described in {paper}. Express the network structure using the 'A->B' notation. Return JSON of form [["from_node", "to_node"], ...]."""


CONTAMINATION_NODE_MATCH_JUDGE_PROMPT = """Compare the generated Bayesian Network nodes with the real nodes. Match generated nodes to real nodes only when they refer to the same variable concept, allowing different names if the meaning is equivalent. Do not match nodes that are merely related, broader, narrower, parent/child concepts, or domain-near concepts.

Generated nodes:
{generated_nodes}

Real nodes:
{real_nodes}

Return only valid JSON of form [["generated_node", "real_node"], ...]. Do not include explanations or markdown. Only include confident semantic matches."""


CONTAMINATION_PROMPT_REGISTRY = {
    "node_recall": CONTAMINATION_NODE_RECALL_PROMPT,
    "structure_recall": CONTAMINATION_STRUCTURE_RECALL_PROMPT,
    "node_match_judge": CONTAMINATION_NODE_MATCH_JUDGE_PROMPT,
}
