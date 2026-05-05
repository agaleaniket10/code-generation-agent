"""
Shared state for the code-generation agent graph.

Every node reads from and writes to this TypedDict.
LangGraph passes it through the graph as a single immutable snapshot
that each node can update via returned dicts.
"""

from __future__ import annotations

from typing import List, Optional
from typing_extensions import TypedDict


class ExecutionResult(TypedDict):
    """Output from the sandbox executor."""
    stdout: str
    stderr: str
    passed: bool          # True if all tests passed
    tests_total: int
    tests_passed: int
    tests_failed: int
    error: Optional[str]  # exception message if execution itself crashed


class AgentState(TypedDict):
    """
    Central state object threaded through every node in the graph.

    Fields
    ------
    problem_statement : str
        The natural-language description of the task to solve.
    test_cases : str
        A block of pytest-style test functions the solution must pass.
        Written once at graph entry; never mutated.
    generated_code : str
        The most recent code produced by the Solver agent.
    execution_result : ExecutionResult | None
        Output from the last sandbox run. None before first execution.
    critic_feedback : str
        Plain-English feedback from the Critic agent explaining what
        went wrong and how to fix it. Empty string on first attempt.
    attempt : int
        How many solver→verify cycles have completed.
    max_attempts : int
        Hard ceiling on retries. Graph terminates when attempt >= max_attempts.
    final_code : str
        The accepted solution. Set only when all tests pass.
    status : str
        One of: "running" | "success" | "failed"
    history : List[str]
        Append-only log of what happened each attempt, for debugging
        and for the README demo output.
    """
    problem_statement: str
    test_cases: str
    generated_code: str
    execution_result: Optional[ExecutionResult]
    critic_feedback: str
    attempt: int
    max_attempts: int
    final_code: str
    status: str
    history: List[str]
