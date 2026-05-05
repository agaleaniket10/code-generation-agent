"""
Critic node — uses llama3.1 via Ollama to analyse test failures
and produce targeted, actionable fix instructions for the solver.

The critic never rewrites code — it only explains what is wrong.
This separation of concerns mirrors how real code review works and
keeps the solver accountable for producing correct output.
"""

from __future__ import annotations

from langchain_ollama import ChatOllama
from langchain_core.messages import SystemMessage, HumanMessage

import config
from graph.state import AgentState
from graph.prompts import CRITIC_SYSTEM, CRITIC_PROMPT

# ── Module-level LLM instance ────────────────────────────────────────────────
_critic_llm = ChatOllama(
    model=config.CRITIC_MODEL,
    base_url=config.OLLAMA_BASE_URL,
    temperature=config.CRITIC_TEMPERATURE,
)


def critic_node(state: AgentState) -> dict:
    attempt = state["attempt"]
    result = state.get("execution_result", {})

    # Combine stdout and stderr into a single test output block
    stdout = result.get("stdout", "").strip()
    stderr = result.get("stderr", "").strip()
    test_output = "\n".join(filter(None, [stdout, stderr])) or "(no output captured)"

    # ── Build prompt ─────────────────────────────────────────────────────
    human_text = CRITIC_PROMPT.format(
        problem_statement=state["problem_statement"],
        generated_code=state.get("generated_code", ""),
        test_output=test_output,
        tests_failed=result.get("tests_failed", "?"),
        tests_total=result.get("tests_total", "?"),
    )

    messages = [
        SystemMessage(content=CRITIC_SYSTEM),
        HumanMessage(content=human_text),
    ]

    # ── Call LLM ─────────────────────────────────────────────────────────
    print(
        f"  → Critic (attempt {attempt}): calling {config.CRITIC_MODEL}...", flush=True
    )
    response = _critic_llm.invoke(messages)
    critic_feedback = response.content.strip()

    log_entry = (
        f"[Attempt {attempt}] Critic: identified issues in "
        f"{result.get('tests_failed', '?')} failing tests"
    )

    return {
        "critic_feedback": critic_feedback,
        "history": state.get("history", []) + [log_entry],
    }
