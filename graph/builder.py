"""
LangGraph graph assembly for the code-generation agent.

Graph topology
--------------

                    ┌─────────┐
                    │  START  │
                    └────┬────┘
                         │
                    ┌────▼────┐
                    │ solver  │  ← generates Python code
                    └────┬────┘
                         │
                    ┌────▼────┐
                    │ verify  │  ← runs code in sandbox, collects test results
                    └────┬────┘
                         │
              ┌──────────▼──────────┐
              │   route_after_verify │  (conditional edge)
              └──────────┬──────────┘
                         │
          ┌──────────────┼──────────────┐
          │              │              │
     tests pass    tests fail      max retries
          │         & retries left   reached
          ▼              │              │
       ┌──────┐    ┌─────▼──────┐      │
       │ END  │    │   critic   │      │
       └──────┘    └─────┬──────┘      │
                         │             │
                    ┌────▼────┐        │
                    │ solver  │◄───────┘ (loops back)
                    └─────────┘

Nodes
-----
- solver  : LLM generates / revises code given problem + critic feedback
- verify  : sandboxed execution, collects pass/fail per test
- critic  : LLM explains failures and suggests targeted fixes

Edges
-----
- solver → verify          (always)
- verify → route           (conditional)
  - "success"  → END
  - "retry"    → critic → solver
  - "give_up"  → END  (max attempts reached)
"""

from langgraph.graph import StateGraph, END

from graph.state import AgentState
from graph.nodes.solver import solver_node
from graph.nodes.verifier import verifier_node
from graph.nodes.critic import critic_node


def route_after_verify(state: AgentState) -> str:
    """
    Conditional edge function called after the verifier node.

    Returns
    -------
    "success"  → graph ends, solution accepted
    "give_up"  → graph ends, max attempts exhausted
    "retry"    → route to critic for feedback, then back to solver
    """
    result = state.get("execution_result")

    # All tests passed
    if result and result["passed"]:
        return "success"

    # Hit the retry ceiling
    if state["attempt"] >= state["max_attempts"]:
        return "give_up"

    # Still have attempts left — send to critic
    return "retry"


def build_graph() -> StateGraph:
    """
    Assemble and compile the LangGraph StateGraph.

    Returns a compiled graph ready to be invoked with an initial state.
    """
    graph = StateGraph(AgentState)

    # ── Register nodes ──────────────────────────────────────────────────
    graph.add_node("solver", solver_node)
    graph.add_node("verify", verifier_node)
    graph.add_node("critic", critic_node)

    # ── Entry point ─────────────────────────────────────────────────────
    graph.set_entry_point("solver")

    # ── Unconditional edges ──────────────────────────────────────────────
    graph.add_edge("solver", "verify")
    graph.add_edge("critic", "solver")  # critic always feeds back to solver

    # ── Conditional edge after verify ───────────────────────────────────
    graph.add_conditional_edges(
        "verify",
        route_after_verify,
        {
            "success": END,
            "give_up": END,
            "retry": "critic",
        },
    )

    return graph.compile()
