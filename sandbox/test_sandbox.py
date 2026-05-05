"""
Quick unit test for the sandbox executor — no LLM needed.
Verifies the subprocess isolation, pass/fail parsing, and timeout.

Run:
    python sandbox/test_sandbox.py
"""

import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from sandbox.executor import run_in_sandbox

# ── Test 1: correct code should pass ────────────────────────────────────────
GOOD_CODE = """
import csv

def parse_csv_summary(filepath: str) -> dict:
    with open(filepath, newline='') as f:
        reader = csv.reader(f)
        headers = next(reader)
        rows = list(reader)
    return {
        "row_count": len(rows),
        "column_count": len(headers),
        "column_names": headers,
    }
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

# ── Test 2: broken code should fail ─────────────────────────────────────────
BAD_CODE = """
def parse_csv_summary(filepath: str) -> dict:
    return {"row_count": 0, "column_count": 0, "column_names": []}
"""

# ── Test 3: syntax error should be caught gracefully ────────────────────────
SYNTAX_ERROR_CODE = """
def parse_csv_summary(filepath: str) -> dict
    return {}
"""

# ── Test 4: infinite loop should be killed by timeout ───────────────────────
TIMEOUT_CODE = """
def parse_csv_summary(filepath: str) -> dict:
    while True:
        pass
"""


def run_tests():
    print("=" * 60)
    print("SANDBOX UNIT TESTS")
    print("=" * 60)

    # Test 1
    print("\n[1] Correct code → expect PASS")
    r = run_in_sandbox(GOOD_CODE, TEST_CASES)
    assert r["passed"] is True, f"Expected pass, got: {r}"
    assert r["tests_passed"] == 3
    assert r["tests_failed"] == 0
    print(f"    ✓ {r['tests_passed']}/{r['tests_total']} passed")

    # Test 2
    print("\n[2] Wrong return values → expect FAIL")
    r = run_in_sandbox(BAD_CODE, TEST_CASES)
    assert r["passed"] is False, f"Expected fail, got: {r}"
    assert r["tests_failed"] > 0
    print(f"    ✓ {r['tests_failed']} tests failed as expected")

    # Test 3
    print("\n[3] Syntax error → expect graceful FAIL (no crash)")
    r = run_in_sandbox(SYNTAX_ERROR_CODE, TEST_CASES)
    assert r["passed"] is False
    print(f"    ✓ Syntax error caught gracefully, passed={r['passed']}")

    # Test 4 — uses a short timeout override
    print("\n[4] Infinite loop → expect TIMEOUT (30s default, overriding to 3s)")
    import sandbox.executor as ex

    original = ex.SANDBOX_TIMEOUT_SECS
    ex.SANDBOX_TIMEOUT_SECS = 3
    r = run_in_sandbox(TIMEOUT_CODE, TEST_CASES)
    ex.SANDBOX_TIMEOUT_SECS = original
    assert r["passed"] is False
    assert r["error"] == "TimeoutExpired"
    print(f"    ✓ Timeout caught: error={r['error']}")

    print("\n" + "=" * 60)
    print("All sandbox unit tests passed ✓")
    print("=" * 60)


if __name__ == "__main__":
    run_tests()
