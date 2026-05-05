"""
Verifier node — executes generated code in a subprocess sandbox
and returns structured test results.

The sandbox writes solution.py + test_solution.py to a temp directory,
runs pytest as a subprocess, parses the output, then deletes the temp dir.

No eval(), no exec() — the LLM's code never runs inside the agent process.
"""

from __future__ import annotations

from sandbox.executor import run_in_sandbox
from graph.state import AgentState


def verifier_node(state: AgentState) -> dict:
    attempt = state["attempt"]
    generated_code = state.get("generated_code", "")
    test_cases = state.get("test_cases", "")

    print(f"  → Verifier (attempt {attempt}): running pytest in sandbox...", flush=True)

    # ── Run in isolated subprocess ───────────────────────────────────────
    execution_result = run_in_sandbox(
        generated_code=generated_code,
        test_cases=test_cases,
    )

    # ── Build log entry ──────────────────────────────────────────────────
    status_icon = "✓" if execution_result["passed"] else "✗"
    log_entry = (
        f"[Attempt {attempt}] Verifier {status_icon}: "
        f"{execution_result['tests_passed']}/{execution_result['tests_total']} tests passed"
    )

    # ── Update status if all tests passed ────────────────────────────────
    updates: dict = {
        "execution_result": execution_result,
        "history": state.get("history", []) + [log_entry],
    }

    if execution_result["passed"]:
        updates["final_code"] = generated_code
        updates["status"] = "success"

    return updates
