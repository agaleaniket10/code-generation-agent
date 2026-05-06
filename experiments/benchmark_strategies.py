"""
Benchmark runner — compares 3 prompting strategies across all demo problems.

For each (strategy, problem) pair, runs the agent and records:
  - pass/fail on first attempt
  - total attempts needed
  - total time taken
  - whether it ultimately succeeded

Results are saved to experiments/results/benchmark_results.json
and printed as a formatted table.

Run:
    python experiments/benchmark_strategies.py

This takes ~10-15 minutes (3 strategies × 4 problems × 1 LLM call each minimum).
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from typing import Optional

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from langchain_ollama import ChatOllama
from langchain_core.messages import SystemMessage, HumanMessage

import config
from sandbox.executor import run_in_sandbox
from problems.catalogue import PROBLEMS
from experiments.prompting_strategies import STRATEGIES


# ── Results directory ─────────────────────────────────────────────────────────
RESULTS_DIR = Path(__file__).parent / "results"
RESULTS_DIR.mkdir(exist_ok=True)


def _strip_fences(text: str) -> str:
    """Remove markdown code fences if present."""
    import re

    pattern = r"^```(?:python)?\n?(.*?)```$"
    match = re.search(pattern, text.strip(), re.DOTALL)
    return match.group(1).strip() if match else text.strip()


def run_single(
    strategy_key: str,
    problem: dict,
    max_attempts: int = 3,
) -> dict:
    """
    Run one (strategy, problem) pair and return a result dict.

    Uses the strategy's prompts directly (bypasses LangGraph for
    cleaner isolation — we're testing prompts, not graph topology).
    """
    strategy = STRATEGIES[strategy_key]
    llm = ChatOllama(
        model=config.SOLVER_MODEL,
        base_url=config.OLLAMA_BASE_URL,
        temperature=config.SOLVER_TEMPERATURE,
    )

    start = time.time()
    passed_on_attempt: Optional[int] = None
    attempts = 0
    generated_code = ""
    critic_feedback = ""
    first_attempt_passed = False

    for attempt in range(1, max_attempts + 1):
        attempts = attempt

        # ── Build prompt ─────────────────────────────────────────────
        if attempt == 1:
            human_text = strategy["first_attempt"].format(
                problem_statement=problem["problem_statement"],
                test_cases=problem["test_cases"],
            )
        else:
            human_text = strategy["retry"].format(
                problem_statement=problem["problem_statement"],
                test_cases=problem["test_cases"],
                critic_feedback=critic_feedback,
                generated_code=generated_code,
            )

        messages = [
            SystemMessage(content=strategy["system"]),
            HumanMessage(content=human_text),
        ]

        # ── Call LLM ─────────────────────────────────────────────────
        response = llm.invoke(messages)
        raw = response.content

        # ── Extract code ──────────────────────────────────────────────
        generated_code = _strip_fences(strategy["extract_code"](raw))

        # ── Run in sandbox ────────────────────────────────────────────
        result = run_in_sandbox(generated_code, problem["test_cases"])

        if attempt == 1 and result["passed"]:
            first_attempt_passed = True

        if result["passed"]:
            passed_on_attempt = attempt
            break
        else:
            # Simple critic feedback for retry (reuse existing critic prompt)
            stdout = result.get("stdout", "").strip()
            stderr = result.get("stderr", "").strip()
            critic_feedback = (
                f"{result['tests_failed']}/{result['tests_total']} tests failed.\n"
                f"Output:\n{stdout}\n{stderr}"
            )

    elapsed = time.time() - start

    return {
        "strategy": strategy_key,
        "strategy_name": strategy["name"],
        "problem": problem["name"],
        "success": passed_on_attempt is not None,
        "first_attempt_pass": first_attempt_passed,
        "attempts_needed": passed_on_attempt if passed_on_attempt else attempts,
        "elapsed_seconds": round(elapsed, 1),
        "tests_passed": result["tests_passed"],
        "tests_total": result["tests_total"],
    }


def run_benchmark(max_attempts: int = 3) -> list[dict]:
    """Run all strategies × all problems and return results."""
    results = []
    total = len(STRATEGIES) * len(PROBLEMS)
    done = 0

    print("=" * 70)
    print("PROMPTING STRATEGY BENCHMARK")
    print(
        f"Model: {config.SOLVER_MODEL}  |  "
        f"{len(STRATEGIES)} strategies × {len(PROBLEMS)} problems = {total} runs"
    )
    print("=" * 70)

    for strategy_key in STRATEGIES:
        strategy = STRATEGIES[strategy_key]
        print(f"\n── Strategy: {strategy['name']} ──────────────────────────────")
        print(f"   {strategy['description']}")

        for problem in PROBLEMS:
            done += 1
            print(f"\n   [{done}/{total}] {problem['name']}...", end=" ", flush=True)

            result = run_single(strategy_key, problem, max_attempts)
            results.append(result)

            status = "✓ PASS" if result["success"] else "✗ FAIL"
            first = (
                "(1st attempt)"
                if result["first_attempt_pass"]
                else f"(attempt {result['attempts_needed']})"
            )
            print(f"{status} {first}  [{result['elapsed_seconds']}s]")

    return results


def print_summary_table(results: list[dict]) -> None:
    """Print a formatted comparison table."""
    print("\n" + "=" * 70)
    print("RESULTS SUMMARY")
    print("=" * 70)

    # Per-strategy summary
    print(
        f"\n{'Strategy':<20} {'Problems Solved':<18} {'1st Attempt %':<16} {'Avg Time'}"
    )
    print(f"{'─'*20} {'─'*18} {'─'*16} {'─'*10}")

    for strategy_key, strategy in STRATEGIES.items():
        strategy_results = [r for r in results if r["strategy"] == strategy_key]
        solved = sum(1 for r in strategy_results if r["success"])
        first_pass = sum(1 for r in strategy_results if r["first_attempt_pass"])
        avg_time = sum(r["elapsed_seconds"] for r in strategy_results) / len(
            strategy_results
        )
        first_pct = (first_pass / len(strategy_results)) * 100

        print(
            f"{strategy['name']:<20} {solved}/{len(strategy_results):<16}  "
            f"{first_pct:.0f}%{'':<12} {avg_time:.1f}s"
        )

    # Per-problem breakdown
    print(f"\n{'Problem':<22} {'Direct':<14} {'CoT':<14} {'Few-Shot'}")
    print(f"{'─'*22} {'─'*14} {'─'*14} {'─'*14}")

    for problem in PROBLEMS:
        row = f"{problem['name']:<22}"
        for strategy_key in STRATEGIES:
            r = next(
                r
                for r in results
                if r["strategy"] == strategy_key and r["problem"] == problem["name"]
            )
            cell = "✓" if r["success"] else "✗"
            if r["first_attempt_pass"]:
                cell += " (1st)"
            else:
                cell += f" ({r['attempts_needed']}x)"
            row += f" {cell:<14}"
        print(row)

    print()


def save_results(results: list[dict]) -> Path:
    """Save results to JSON for future reference."""
    output_path = RESULTS_DIR / "benchmark_results.json"
    with open(output_path, "w") as f:
        json.dump(
            {
                "model": config.SOLVER_MODEL,
                "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
                "results": results,
            },
            f,
            indent=2,
        )
    return output_path


def main():
    results = run_benchmark(max_attempts=3)
    print_summary_table(results)
    path = save_results(results)
    print(f"Results saved to: {path}")
    print("\nNext: review experiments/results/benchmark_results.json")
    print("      and update docs/experiments.md with findings.")


if __name__ == "__main__":
    main()
