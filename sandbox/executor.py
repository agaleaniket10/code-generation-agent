"""
Sandboxed code executor.

Design
------
The LLM-generated code is written to a temporary directory alongside
the test cases, then pytest is invoked in a subprocess. This approach:

  1. Isolates execution — bad code cannot crash or corrupt the agent process
  2. Captures real pytest output — the critic gets the actual failure messages
  3. Parses pytest's JSON report — gives structured pass/fail counts
  4. Enforces a hard timeout — runaway code is killed after SANDBOX_TIMEOUT_SECS

Temp directory layout (created fresh each run, deleted on exit):

    /tmp/cga_sandbox_<uuid>/
    ├── solution.py      ← LLM-generated code
    ├── test_solution.py ← test cases (imports solution.py)
    └── .pytest_cache/   ← created by pytest, cleaned up with the dir

The test file prepends `from solution import *` so test functions can
call the solution's functions directly without any import boilerplate
in the test cases themselves.
"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import textwrap
import uuid
from pathlib import Path
from typing import Optional

import config
from graph.state import ExecutionResult

# Hard timeout for the subprocess (seconds)
SANDBOX_TIMEOUT_SECS: int = int(__import__("os").getenv("SANDBOX_TIMEOUT", "30"))


def _build_test_file(test_cases: str) -> str:
    """
    Wrap the raw test case block in a proper pytest module.

    Prepends `from solution import *` so test functions can call
    solution functions without explicit imports.
    """
    header = "from solution import *\n\n"
    return header + textwrap.dedent(test_cases)


def _parse_pytest_output(stdout: str, stderr: str, returncode: int) -> dict:
    """
    Parse pytest's terminal output to extract pass/fail counts.

    pytest exit codes:
      0 → all tests passed
      1 → some tests failed
      2 → interrupted (e.g. keyboard interrupt)
      3 → internal error
      4 → command-line usage error
      5 → no tests collected

    We parse the summary line: "X passed", "X failed", "X error"
    """
    import re

    tests_passed = 0
    tests_failed = 0
    tests_error = 0

    # Match lines like: "2 passed, 1 failed" or "3 passed" or "2 failed"
    passed_match = re.search(r"(\d+) passed", stdout)
    failed_match = re.search(r"(\d+) failed", stdout)
    error_match = re.search(r"(\d+) error", stdout)

    if passed_match:
        tests_passed = int(passed_match.group(1))
    if failed_match:
        tests_failed = int(failed_match.group(1))
    if error_match:
        tests_error = int(error_match.group(1))

    tests_total = tests_passed + tests_failed + tests_error

    # If pytest collected nothing (exit code 5 or no summary line found),
    # treat it as a total failure — the code likely has a syntax error
    if tests_total == 0 and returncode != 0:
        # Try to count test functions from stderr/stdout as a fallback
        test_count = len(re.findall(r"FAILED|ERROR|PASSED", stdout))
        tests_total = max(test_count, 1)
        tests_failed = tests_total

    passed = (returncode == 0) and (tests_passed > 0) and (tests_failed == 0)

    return {
        "tests_passed": tests_passed,
        "tests_failed": tests_failed + tests_error,
        "tests_total": tests_total,
        "passed": passed,
    }


def run_in_sandbox(
    generated_code: str,
    test_cases: str,
) -> ExecutionResult:
    """
    Execute generated_code against test_cases in an isolated subprocess.

    Parameters
    ----------
    generated_code : str
        Python source code produced by the solver LLM.
    test_cases : str
        pytest-style test functions (no imports needed — solution is auto-imported).

    Returns
    -------
    ExecutionResult
        Structured result with pass/fail counts and raw output.
    """
    sandbox_dir = Path(tempfile.mkdtemp(prefix="cga_sandbox_"))

    try:
        # ── Write files ──────────────────────────────────────────────────
        solution_file = sandbox_dir / "solution.py"
        test_file = sandbox_dir / "test_solution.py"

        solution_file.write_text(generated_code, encoding="utf-8")
        test_file.write_text(_build_test_file(test_cases), encoding="utf-8")

        # ── Run pytest in subprocess ─────────────────────────────────────
        result = subprocess.run(
            [
                sys.executable,  # use the same Python as the agent
                "-m",
                "pytest",
                str(test_file),
                "-v",  # verbose: shows each test name + result
                "--tb=short",  # short tracebacks — enough for the critic
                "--no-header",
                "-p",
                "no:cacheprovider",
            ],
            capture_output=True,
            text=True,
            timeout=SANDBOX_TIMEOUT_SECS,
            cwd=str(sandbox_dir),  # working dir = sandbox, not agent root
        )

        stdout = result.stdout
        stderr = result.stderr
        returncode = result.returncode
        error: Optional[str] = None

    except subprocess.TimeoutExpired:
        stdout = ""
        stderr = f"Execution timed out after {SANDBOX_TIMEOUT_SECS} seconds."
        returncode = -1
        error = "TimeoutExpired"

    except Exception as exc:
        stdout = ""
        stderr = str(exc)
        returncode = -1
        error = type(exc).__name__

    finally:
        # ── Clean up temp directory ──────────────────────────────────────
        import shutil

        shutil.rmtree(sandbox_dir, ignore_errors=True)

    # ── Parse results ────────────────────────────────────────────────────
    counts = _parse_pytest_output(stdout, stderr, returncode)

    return ExecutionResult(
        stdout=stdout,
        stderr=stderr,
        passed=counts["passed"],
        tests_total=counts["tests_total"],
        tests_passed=counts["tests_passed"],
        tests_failed=counts["tests_failed"],
        error=error,
    )
