"""
Solver node — uses llama3.1 via Ollama to generate or revise Python code.

First attempt : given problem + tests, generate a solution from scratch.
Retry attempt : given problem + tests + critic feedback + previous code,
                produce a corrected solution.

The LLM is instructed to return raw Python only (no markdown fences).
A lightweight post-processor strips any accidental fences before the
code is passed to the verifier.
"""

from __future__ import annotations

import re

from langchain_ollama import ChatOllama
from langchain_core.messages import SystemMessage, HumanMessage

import config
from graph.state import AgentState
from graph.prompts import (
    SOLVER_SYSTEM,
    SOLVER_FIRST_ATTEMPT,
    SOLVER_RETRY,
)

# ── Module-level LLM instance (created once, reused across calls) ────────────
_solver_llm = ChatOllama(
    model=config.SOLVER_MODEL,
    base_url=config.OLLAMA_BASE_URL,
    temperature=config.SOLVER_TEMPERATURE,
)


def _strip_markdown_fences(text: str) -> str:
    """
    Remove ```python ... ``` or ``` ... ``` wrappers if the LLM adds them
    despite being told not to. Keeps the inner code intact.
    """
    # Match optional language tag after opening fence
    pattern = r"^```(?:python)?\n?(.*?)```$"
    match = re.search(pattern, text.strip(), re.DOTALL)
    if match:
        return match.group(1).strip()
    return text.strip()


def solver_node(state: AgentState) -> dict:
    attempt = state["attempt"] + 1
    feedback = state.get("critic_feedback", "")
    previous_code = state.get("generated_code", "")

    # ── Build prompt ─────────────────────────────────────────────────────
    if not feedback:
        # First attempt — no prior context
        human_text = SOLVER_FIRST_ATTEMPT.format(
            problem_statement=state["problem_statement"],
            test_cases=state["test_cases"],
        )
        log_entry = f"[Attempt {attempt}] Solver: generating solution from scratch"
    else:
        # Retry — include critic feedback and previous failing code
        human_text = SOLVER_RETRY.format(
            problem_statement=state["problem_statement"],
            test_cases=state["test_cases"],
            critic_feedback=feedback,
            generated_code=previous_code,
        )
        log_entry = (
            f"[Attempt {attempt}] Solver: revising code based on critic feedback"
        )

    messages = [
        SystemMessage(content=SOLVER_SYSTEM),
        HumanMessage(content=human_text),
    ]

    # ── Call LLM ─────────────────────────────────────────────────────────
    print(
        f"  → Solver (attempt {attempt}): calling {config.SOLVER_MODEL}...", flush=True
    )
    response = _solver_llm.invoke(messages)
    raw_code = response.content

    # ── Post-process ─────────────────────────────────────────────────────
    generated_code = _strip_markdown_fences(raw_code)

    return {
        "generated_code": generated_code,
        "attempt": attempt,
        "history": state.get("history", []) + [log_entry],
        "status": "running",
    }
