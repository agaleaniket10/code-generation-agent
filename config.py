"""
Central configuration for the code-generation agent.

All model names, timeouts, and tuning knobs live here.
Override any value via environment variable.
"""

import os

# ── Model assignments ────────────────────────────────────────────────────────
# llama3.1 has the best reasoning of the three available models;
# used for the solver (code generation) and critic (failure analysis).
# mistral is the fallback if llama3.1 is unavailable.

SOLVER_MODEL: str = os.getenv("SOLVER_MODEL", "llama3.1")
CRITIC_MODEL: str = os.getenv("CRITIC_MODEL", "llama3.1")

# Ollama base URL — default works for local installs
OLLAMA_BASE_URL: str = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")

# ── LLM generation parameters ────────────────────────────────────────────────
# temperature=0 → deterministic, reproducible code generation
# Low temperature is critical for code: we want the most likely correct token,
# not creative variation.
SOLVER_TEMPERATURE: float = float(os.getenv("SOLVER_TEMPERATURE", "0"))
CRITIC_TEMPERATURE: float = float(os.getenv("CRITIC_TEMPERATURE", "0.2"))

# ── Graph parameters ─────────────────────────────────────────────────────────
DEFAULT_MAX_ATTEMPTS: int = int(os.getenv("MAX_ATTEMPTS", "3"))
