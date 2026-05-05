"""
End-to-end smoke test — Part 3 (COMPLETE).

Validates the full pipeline:
  1. Solver generates Python code via llama3.1
  2. Verifier runs the code in a sandboxed subprocess with pytest
  3. If tests fail, Critic analyses the failure via llama3.1
  4. Solver retries with the critic's feedback
  5. Loop continues until tests pass or max_attempts is reached

This is the real system — no stubs, no mocks.

Run:
    python smoke_test.py
"""

from graph.builder import build_graph
from graph.state import AgentState
import config

PROBLEM = """
Write a function called parse_csv_summary(filepath: str) -> dict that:
- reads a CSV file at the given filepath
- returns a dict with exactly these keys:
    row_count    : int  — number of data rows (excluding the header)
    column_count : int  — number of columns
    column_names : list — list of column header strings in order
"""

TEST_CASES = """
def test_row_count(tmp_path):
    f = tmp_path / "data.csv"
    f.write_text("a,b,c\\n1,2,3\\n4,5,6\\n")
    result = parse_csv_summary(str(f))
    assert result["row_count"] == 2

def test_column_count(tmp_path):
    f = tmp_path / "data.csv"
    f.write_text("a,b,c\\n1,2,3\\n")
    result = parse_csv_summary(str(f))
    assert result["column_count"] == 3

def test_column_names(tmp_path):
    f = tmp_path / "data.csv"
    f.write_text("name,age\\nAlice,30\\n")
    result = parse_csv_summary(str(f))
    assert result["column_names"] == ["name", "age"]
"""


def main():
    graph = build_graph()

    initial_state: AgentState = {
        "problem_statement": PROBLEM,
        "test_cases": TEST_CASES,
        "generated_code": "",
        "execution_result": None,
        "critic_feedback": "",
        "attempt": 0,
        "max_attempts": 3,
        "final_code": "",
        "status": "running",
        "history": [],
    }

    print("=" * 70)
    print("CODE-GENERATION AGENT — End-to-End Test")
    print(f"Solver model : {config.SOLVER_MODEL}")
    print(f"Critic model : {config.CRITIC_MODEL}")
    print(f"Max attempts : {initial_state['max_attempts']}")
    print("=" * 70)

    final_state = graph.invoke(initial_state)

    print("\n" + "─" * 70)
    print("EXECUTION HISTORY")
    print("─" * 70)
    for entry in final_state["history"]:
        print(" ", entry)

    print("\n" + "─" * 70)
    print("FINAL RESULT")
    print("─" * 70)
    print(f"Status       : {final_state['status'].upper()}")
    print(f"Attempts used: {final_state['attempt']} / {final_state['max_attempts']}")

    result = final_state.get("execution_result")
    if result:
        print(f"Tests passed : {result['tests_passed']}/{result['tests_total']}")

    if final_state["status"] == "success":
        print("\n" + "─" * 70)
        print("ACCEPTED SOLUTION")
        print("─" * 70)
        print(final_state["final_code"])
        print("\n✓ All tests passed. Solution accepted.")
    else:
        print("\n✗ Max attempts reached without passing all tests.")
        print("\n" + "─" * 70)
        print("LAST GENERATED CODE")
        print("─" * 70)
        print(final_state.get("generated_code", "(none)"))
        print("\n" + "─" * 70)
        print("LAST CRITIC FEEDBACK")
        print("─" * 70)
        print(final_state.get("critic_feedback", "(none)"))


if __name__ == "__main__":
    main()
