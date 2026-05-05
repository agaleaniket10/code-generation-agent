"""
Code-Generation Agent — CLI entry point.

Usage
-----
Interactive menu (pick a problem):
    python main.py

Run a specific problem by name:
    python main.py --problem log_parser

Run all problems back-to-back:
    python main.py --all

Override max retry attempts:
    python main.py --problem json_transform --attempts 5

Available problem names:
    csv_summary, log_parser, json_transform, word_frequency
"""

from __future__ import annotations

import argparse
import textwrap
import time
from typing import Optional

import config
from graph.builder import build_graph
from graph.state import AgentState
from problems.catalogue import PROBLEMS, PROBLEMS_BY_NAME


# ── Terminal colours (gracefully disabled if not supported) ──────────────────
class C:
    RESET = "\033[0m"
    BOLD = "\033[1m"
    GREEN = "\033[92m"
    RED = "\033[91m"
    YELLOW = "\033[93m"
    CYAN = "\033[96m"
    DIM = "\033[2m"


def _header(text: str, width: int = 70) -> str:
    return f"\n{C.BOLD}{'─' * width}\n{text}\n{'─' * width}{C.RESET}"


def _print_menu() -> None:
    print(_header("CODE-GENERATION AGENT  —  Problem Menu"))
    for i, p in enumerate(PROBLEMS, 1):
        print(f"  {C.CYAN}{i}{C.RESET}. {C.BOLD}{p['name']}{C.RESET}")
        print(f"     {C.DIM}{p['description']}{C.RESET}")
    print(f"  {C.CYAN}0{C.RESET}. Exit")
    print()


def _run_problem(problem: dict, max_attempts: int) -> dict:
    """Run the agent on a single problem and return the final state."""
    graph = build_graph()

    initial_state: AgentState = {
        "problem_statement": problem["problem_statement"],
        "test_cases": problem["test_cases"],
        "generated_code": "",
        "execution_result": None,
        "critic_feedback": "",
        "attempt": 0,
        "max_attempts": max_attempts,
        "final_code": "",
        "status": "running",
        "history": [],
    }

    print(_header(f"PROBLEM: {problem['name'].upper()}"))
    print(f"{C.DIM}{textwrap.dedent(problem['description'])}{C.RESET}")
    print(f"\n  Solver : {config.SOLVER_MODEL}")
    print(f"  Critic : {config.CRITIC_MODEL}")
    print(f"  Max attempts : {max_attempts}\n")

    start = time.time()
    final_state = graph.invoke(initial_state)
    elapsed = time.time() - start

    _print_result(final_state, elapsed)
    return final_state


def _print_result(state: dict, elapsed: float) -> None:
    """Pretty-print the final state after a run."""
    status = state["status"]
    result = state.get("execution_result") or {}

    print(_header("EXECUTION TRACE"))
    for entry in state["history"]:
        # Colour-code by node type
        if "Solver" in entry:
            icon = f"{C.CYAN}⚙{C.RESET}"
        elif "Verifier ✓" in entry:
            icon = f"{C.GREEN}✓{C.RESET}"
        elif "Verifier ✗" in entry:
            icon = f"{C.RED}✗{C.RESET}"
        elif "Critic" in entry:
            icon = f"{C.YELLOW}⚑{C.RESET}"
        else:
            icon = " "
        print(f"  {icon}  {entry}")

    print(_header("RESULT"))
    if status == "success":
        print(
            f"  {C.GREEN}{C.BOLD}✓ SUCCESS{C.RESET}  —  "
            f"{result.get('tests_passed', '?')}/{result.get('tests_total', '?')} tests passed  "
            f"in {state['attempt']} attempt(s)  [{elapsed:.1f}s]"
        )
        print(_header("ACCEPTED SOLUTION"))
        print(state["final_code"])
    else:
        print(
            f"  {C.RED}{C.BOLD}✗ FAILED{C.RESET}  —  "
            f"max attempts ({state['max_attempts']}) reached  [{elapsed:.1f}s]"
        )
        print(
            f"  Tests passed: {result.get('tests_passed', 0)}/{result.get('tests_total', '?')}"
        )
        print(_header("LAST GENERATED CODE"))
        print(state.get("generated_code", "(none)"))
        print(_header("LAST CRITIC FEEDBACK"))
        print(state.get("critic_feedback", "(none)"))

    print()


def _interactive_mode(max_attempts: int) -> None:
    """Show a menu and let the user pick problems to run."""
    graph_built = False  # lazy — only build on first use

    while True:
        _print_menu()
        try:
            choice = input(f"{C.BOLD}Select a problem (0 to exit): {C.RESET}").strip()
        except (KeyboardInterrupt, EOFError):
            print("\nBye.")
            break

        if choice == "0":
            print("Bye.")
            break

        try:
            idx = int(choice) - 1
            if not (0 <= idx < len(PROBLEMS)):
                raise ValueError
        except ValueError:
            print(
                f"{C.RED}Invalid choice. Enter a number between 0 and {len(PROBLEMS)}.{C.RESET}\n"
            )
            continue

        problem = PROBLEMS[idx]
        _run_problem(problem, max_attempts)

        try:
            again = (
                input(f"\n{C.BOLD}Run another problem? [y/N]: {C.RESET}")
                .strip()
                .lower()
            )
        except (KeyboardInterrupt, EOFError):
            print("\nBye.")
            break

        if again != "y":
            print("Bye.")
            break


def _run_all(max_attempts: int) -> None:
    """Run every problem in the catalogue and print a summary table."""
    results = []
    total_start = time.time()

    for problem in PROBLEMS:
        state = _run_problem(problem, max_attempts)
        results.append(
            {
                "name": problem["name"],
                "status": state["status"],
                "attempts": state["attempt"],
                "tests_passed": (state.get("execution_result") or {}).get(
                    "tests_passed", 0
                ),
                "tests_total": (state.get("execution_result") or {}).get(
                    "tests_total", "?"
                ),
            }
        )

    total_elapsed = time.time() - total_start

    print(_header("SUMMARY"))
    print(f"  {'Problem':<20} {'Status':<10} {'Attempts':<10} {'Tests'}")
    print(f"  {'─'*20} {'─'*10} {'─'*10} {'─'*10}")
    for r in results:
        status_str = (
            f"{C.GREEN}SUCCESS{C.RESET}"
            if r["status"] == "success"
            else f"{C.RED}FAILED{C.RESET} "
        )
        print(
            f"  {r['name']:<20} {status_str:<10}  "
            f"{r['attempts']:<10} {r['tests_passed']}/{r['tests_total']}"
        )

    passed = sum(1 for r in results if r["status"] == "success")
    print(
        f"\n  {C.BOLD}{passed}/{len(results)} problems solved  [{total_elapsed:.1f}s total]{C.RESET}\n"
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Code-Generation Agent — LLM writes code, sandbox verifies it.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=textwrap.dedent(
            """
        Examples:
          python main.py                          # interactive menu
          python main.py --problem log_parser     # run one problem
          python main.py --all                    # run all problems
          python main.py --all --attempts 5       # run all with 5 retries
        """
        ),
    )
    parser.add_argument(
        "--problem",
        choices=list(PROBLEMS_BY_NAME.keys()),
        help="Run a specific problem by name",
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help="Run all problems in the catalogue",
    )
    parser.add_argument(
        "--attempts",
        type=int,
        default=config.DEFAULT_MAX_ATTEMPTS,
        help=f"Max solver retry attempts (default: {config.DEFAULT_MAX_ATTEMPTS})",
    )

    args = parser.parse_args()

    if args.all:
        _run_all(args.attempts)
    elif args.problem:
        problem = PROBLEMS_BY_NAME[args.problem]
        _run_problem(problem, args.attempts)
    else:
        _interactive_mode(args.attempts)


if __name__ == "__main__":
    main()
