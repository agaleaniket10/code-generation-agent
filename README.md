# code-generation-agent

A **multi-agent system with verifiable reasoning** — an LLM writes Python code, a sandbox executes it against real tests, and a critic provides targeted feedback until all tests pass or max attempts are reached.

Built with **LangGraph** + **Ollama**. Runs fully locally — no API keys, no cloud.

---

## Architecture

```mermaid
flowchart TD
    START([START]) --> solver

    solver["⚙️ Solver\nllama3.1 generates code"]
    verify["🔬 Verifier\npytest in subprocess sandbox"]
    critic["🔍 Critic\nllama3.1 analyses failures"]
    SUCCESS([✅ END — accepted])
    FAIL([❌ END — max attempts])

    solver --> verify

    verify --> route{Route}
    route -->|all tests pass| SUCCESS
    route -->|tests fail + retries left| critic
    route -->|max attempts reached| FAIL

    critic --> solver

    style solver fill:#4A90D9,color:#fff,stroke:#2c6fad
    style verify fill:#27AE60,color:#fff,stroke:#1a7a42
    style critic fill:#E67E22,color:#fff,stroke:#b35c0a
    style SUCCESS fill:#2ECC71,color:#fff,stroke:#27ae60
    style FAIL fill:#E74C3C,color:#fff,stroke:#c0392b
    style route fill:#8E44AD,color:#fff,stroke:#6c3483
```

### How it works

| Step | Agent | What happens |
|------|-------|-------------|
| 1 | **Solver** | `llama3.1` generates Python code from the problem statement |
| 2 | **Verifier** | Code is written to a temp dir, `pytest` runs in a subprocess, results are parsed |
| 3a | **→ Success** | All tests pass → solution accepted, graph ends |
| 3b | **→ Critic** | Tests fail → `llama3.1` analyses stdout/stderr and writes targeted fix instructions |
| 4 | **→ Solver** | Solver retries with critic feedback + previous failing code |
| 5 | **→ Give up** | Max attempts reached → graph ends with failure report |

The key insight: **verification is objective** — tests pass or fail, no LLM-as-judge subjectivity. This mirrors the pattern used in OpenAI's o1/o3 reasoning models.

---

## Stack

| Layer | Tool |
|-------|------|
| Agent orchestration | [LangGraph](https://github.com/langchain-ai/langgraph) |
| LLM inference | [Ollama](https://ollama.com) (`llama3.1`) |
| Code execution | `subprocess` + `pytest` |
| Language | Python 3.9+ |

---

## Project Structure

```
code-generation-agent/
├── main.py                  # CLI — interactive menu, --problem, --all flags
├── config.py                # Model names, temperatures, timeouts (env overrides)
├── requirements.txt
├── smoke_test.py            # End-to-end validation (no args needed)
│
├── graph/
│   ├── state.py             # AgentState TypedDict — single source of truth
│   ├── builder.py           # LangGraph graph assembly + conditional routing
│   ├── prompts.py           # All prompt templates in one place
│   └── nodes/
│       ├── solver.py        # LLM code generation node
│       ├── verifier.py      # Sandbox execution node
│       └── critic.py        # LLM failure analysis node
│
├── sandbox/
│   ├── executor.py          # Subprocess runner, pytest output parser, timeout
│   └── test_sandbox.py      # Unit tests: pass / fail / syntax error / timeout
│
└── problems/
    └── catalogue.py         # 4 demo problems with full test suites
```

---

## Setup

### 1. Install Ollama and pull the model

```bash
# macOS
brew install ollama
ollama pull llama3.1
```

### 2. Clone and install dependencies

```bash
git clone https://github.com/agaleaniket10/code-generation-agent.git
cd code-generation-agent
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

---

## Usage

```bash
# Interactive menu — pick a problem
python main.py

# Run one specific problem
python main.py --problem log_parser

# Run all 4 problems back-to-back
python main.py --all

# Override max retry attempts
python main.py --problem json_transform --attempts 5
```

---

## Demo Problems

All problems are practical data-processing tasks — not LeetCode puzzles.

| Problem | Description | Tests |
|---------|-------------|-------|
| `csv_summary` | Parse a CSV → row count, column count, column names | 4 |
| `log_parser` | Parse app logs → count lines per level (INFO/ERROR/WARNING) | 4 |
| `json_transform` | Flatten nested JSON into dot-notation keys | 6 |
| `word_frequency` | Top-N most frequent words from a text file | 5 |

---

## Example Output

```
──────────────────────────────────────────────────────────────────────
PROBLEM: LOG_PARSER
──────────────────────────────────────────────────────────────────────
  Solver : llama3.1
  Critic : llama3.1
  Max attempts : 3

  → Solver (attempt 1): calling llama3.1...
  → Verifier (attempt 1): running pytest in sandbox...

EXECUTION TRACE
  ⚙  [Attempt 1] Solver: generating solution from scratch
  ✓  [Attempt 1] Verifier ✓: 4/4 tests passed

RESULT
  ✓ SUCCESS  —  4/4 tests passed  in 1 attempt(s)  [13.4s]

ACCEPTED SOLUTION
──────────────────────────────────────────────────────────────────────
import re

def parse_log_levels(filepath: str) -> dict:
    level_counts = {}
    with open(filepath, 'r') as f:
        for line in f:
            match = re.match(r'\[(\w+)\]', line)
            if match:
                level = match.group(1).upper()
                level_counts[level] = level_counts.get(level, 0) + 1
    return level_counts
```

---

## Configuration

All settings in `config.py`, overridable via environment variables:

| Variable | Default | Description |
|----------|---------|-------------|
| `SOLVER_MODEL` | `llama3.1` | Ollama model for code generation |
| `CRITIC_MODEL` | `llama3.1` | Ollama model for failure analysis |
| `OLLAMA_BASE_URL` | `http://localhost:11434` | Ollama API endpoint |
| `SOLVER_TEMPERATURE` | `0` | Deterministic code generation |
| `CRITIC_TEMPERATURE` | `0.2` | Slight variation in feedback |
| `MAX_ATTEMPTS` | `3` | Default retry ceiling |
| `SANDBOX_TIMEOUT` | `30` | Subprocess kill timeout (seconds) |

---

## Testing

```bash
# Full end-to-end test (requires Ollama running)
python smoke_test.py

# Sandbox unit tests — no LLM needed
python sandbox/test_sandbox.py
```

Sandbox test coverage:
- ✅ Correct code passes
- ✅ Wrong output fails with test details for the critic
- ✅ Syntax errors caught gracefully (no agent crash)
- ✅ Infinite loops killed after timeout

---

## Why This Architecture

**Separation of concerns** — solver, verifier, and critic are independent nodes. Each can be swapped (different model, different sandbox, different feedback strategy) without touching the others.

**Objective verification** — the verifier never uses an LLM to judge output quality. Tests either pass or fail. This eliminates hallucinated success and makes the retry signal reliable.

**Subprocess isolation** — LLM-generated code runs in a temp directory as a child process. A crash, infinite loop, or malicious output cannot affect the agent process.

**State as a single source of truth** — `AgentState` is a typed dict threaded through every node. Every decision (route, retry, give up) is made from explicit state fields, not implicit side effects.

---

## License

[MIT](LICENSE)
