"""
Alternative prompting strategies for the solver node.

This module defines 3 different approaches to code generation:
  A. Direct     — "Write code that solves X" (baseline, current approach)
  B. CoT        — "Think step-by-step, then write code"
  C. Few-Shot   — Provide one worked example before the problem

Used by experiments/benchmark_strategies.py to compare effectiveness.
"""

# ── Strategy A: Direct (baseline) ────────────────────────────────────────────
DIRECT_SYSTEM = """You are an expert Python engineer. Your job is to write correct, \
clean Python code that solves the given problem and passes all provided tests.

Rules:
- Output ONLY raw Python code. No markdown fences, no explanations, no comments \
  outside the code itself.
- Do not include the test functions in your output — only the solution code.
- Use only Python standard library modules unless the problem explicitly requires \
  third-party packages.
- Write complete, runnable code. Every function must have a full implementation.
"""

DIRECT_FIRST_ATTEMPT = """Problem:
{problem_statement}

The solution must pass these tests:
{test_cases}

Write the Python solution now:"""

DIRECT_RETRY = """Problem:
{problem_statement}

The solution must pass these tests:
{test_cases}

Your previous attempt failed. Here is the feedback from the code reviewer:
{critic_feedback}

Previous code that failed:
{generated_code}

Write a corrected Python solution now:"""


# ── Strategy B: Chain-of-Thought ─────────────────────────────────────────────
COT_SYSTEM = """You are an expert Python engineer. Your job is to write correct, \
clean Python code that solves the given problem and passes all provided tests.

Rules:
- First, think step-by-step about the solution approach in 2-3 sentences.
- Then write the Python code.
- Output format:
    REASONING: <your step-by-step thinking>
    CODE:
    <your Python code here>
- Do not include the test functions in your output — only the solution code.
- Use only Python standard library modules unless the problem explicitly requires \
  third-party packages.
"""

COT_FIRST_ATTEMPT = """Problem:
{problem_statement}

The solution must pass these tests:
{test_cases}

Think step-by-step, then write the solution:"""

COT_RETRY = """Problem:
{problem_statement}

The solution must pass these tests:
{test_cases}

Your previous attempt failed. Here is the feedback from the code reviewer:
{critic_feedback}

Previous code that failed:
{generated_code}

Think step-by-step about what went wrong, then write a corrected solution:"""


# ── Strategy C: Few-Shot ──────────────────────────────────────────────────────
FEW_SHOT_SYSTEM = """You are an expert Python engineer. Your job is to write correct, \
clean Python code that solves the given problem and passes all provided tests.

Rules:
- Output ONLY raw Python code. No markdown fences, no explanations.
- Do not include the test functions in your output — only the solution code.
- Use only Python standard library modules unless the problem explicitly requires \
  third-party packages.
- Write complete, runnable code. Every function must have a full implementation.
"""

FEW_SHOT_EXAMPLE = """Example problem:
Write a function called count_vowels(text: str) -> int that counts the number of \
vowels (a, e, i, o, u) in the input string, case-insensitive.

Example solution:
def count_vowels(text: str) -> int:
    vowels = "aeiouAEIOU"
    return sum(1 for char in text if char in vowels)
"""

FEW_SHOT_FIRST_ATTEMPT = """Now solve this problem:

Problem:
{problem_statement}

The solution must pass these tests:
{test_cases}

Write the Python solution now:"""

FEW_SHOT_RETRY = """Problem:
{problem_statement}

The solution must pass these tests:
{test_cases}

Your previous attempt failed. Here is the feedback from the code reviewer:
{critic_feedback}

Previous code that failed:
{generated_code}

Write a corrected Python solution now:"""


# ── Strategy registry ─────────────────────────────────────────────────────────
STRATEGIES = {
    "direct": {
        "name": "Direct",
        "description": "Baseline — direct instruction to write code",
        "system": DIRECT_SYSTEM,
        "first_attempt": DIRECT_FIRST_ATTEMPT,
        "retry": DIRECT_RETRY,
        "extract_code": lambda text: text.strip(),  # no special parsing
    },
    "cot": {
        "name": "Chain-of-Thought",
        "description": "Ask LLM to reason step-by-step before coding",
        "system": COT_SYSTEM,
        "first_attempt": COT_FIRST_ATTEMPT,
        "retry": COT_RETRY,
        "extract_code": lambda text: _extract_cot_code(text),
    },
    "few_shot": {
        "name": "Few-Shot",
        "description": "Provide one worked example before the problem",
        "system": FEW_SHOT_SYSTEM,
        "first_attempt": FEW_SHOT_EXAMPLE + "\n\n" + FEW_SHOT_FIRST_ATTEMPT,
        "retry": FEW_SHOT_RETRY,
        "extract_code": lambda text: text.strip(),
    },
}


def _extract_cot_code(text: str) -> str:
    """
    Parse CoT output format:
        REASONING: ...
        CODE:
        <code here>

    Returns just the code block.
    """
    lines = text.split("\n")
    code_lines = []
    in_code_block = False

    for line in lines:
        if line.strip().startswith("CODE:"):
            in_code_block = True
            continue
        if in_code_block:
            code_lines.append(line)

    # If no CODE: marker found, return the whole thing (fallback)
    if not code_lines:
        return text.strip()

    return "\n".join(code_lines).strip()
