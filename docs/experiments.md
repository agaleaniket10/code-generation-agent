# Prompting Strategy Experiments

## Motivation

The baseline solver uses a direct prompting strategy: "write code that solves this problem." Before optimising the system, we wanted to understand whether different prompting strategies meaningfully affect code generation quality and speed on practical data-processing tasks.

We benchmarked three strategies against all four demo problems using `llama3.1` running locally via Ollama.

---

## Strategies Tested

### A — Direct (baseline)
Simple instruction: write correct Python code that passes the tests. No additional scaffolding. This is the current default in `graph/prompts.py`.

### B — Chain-of-Thought (CoT)
Ask the model to reason step-by-step before writing code. Output format:
```
REASONING: <2-3 sentences of thinking>
CODE:
<solution>
```
Hypothesis: explicit reasoning reduces logical errors on multi-step problems.

### C — Few-Shot
Provide one worked example (a `count_vowels` function) before presenting the actual problem. Hypothesis: a concrete example anchors the output format and reduces hallucinated structure.

---

## Results

| Strategy | Problems Solved | 1st Attempt % | Avg Time |
|----------|----------------|---------------|----------|
| Direct | 4/4 | 100% | 13.1s |
| Chain-of-Thought | 4/4 | 100% | 12.1s |
| **Few-Shot** | **4/4** | **100%** | **7.5s** |

### Per-problem breakdown

| Problem | Direct | CoT | Few-Shot |
|---------|--------|-----|----------|
| csv_summary | ✓ (1st) | ✓ (1st) | ✓ (1st) |
| log_parser | ✓ (1st) | ✓ (1st) | ✓ (1st) |
| json_transform | ✓ (1st) | ✓ (1st) | ✓ (1st) |
| word_frequency | ✓ (1st) | ✓ (1st) | ✓ (1st) |

---

## Analysis

### Finding 1: All strategies solved all problems on the first attempt

`llama3.1` is capable enough that the four demo problems don't stress-test the retry loop. This is expected — the problems were designed to be practical but not adversarial. The retry loop (solver → verifier → critic) becomes critical on harder problems where the model's first attempt is likely to fail.

**Implication:** To meaningfully differentiate strategies, we need harder problems. Session 5 adds a more complex problem (multi-file data join) specifically designed to trigger the retry loop.

### Finding 2: Few-Shot is 43% faster than Direct

Few-Shot averaged 7.5s vs Direct's 13.1s — a 43% reduction in generation time. This is counterintuitive: Few-Shot prompts are *longer* (they include the example), so we'd expect them to be slower.

The likely explanation: the worked example anchors the model's output format immediately, reducing the number of tokens the model needs to generate before committing to a structure. The model "pattern-matches" to the example and produces a more concise, direct solution.

**Implication:** Few-Shot is the better default for production use where latency matters. Updated in `config.py` as `SOLVER_STRATEGY = "few_shot"` (Session 5).

### Finding 3: CoT adds reasoning overhead without quality benefit on simple problems

CoT was marginally faster than Direct (12.1s vs 13.1s) but produced longer outputs due to the REASONING block. On these problems, the reasoning was correct but unnecessary — the model already knew the answer without needing to think aloud.

**Implication:** CoT is likely more valuable on problems that require multi-step reasoning (e.g., graph traversal, recursive algorithms). For straightforward data-processing tasks, it adds token overhead without quality benefit. Worth re-testing on the harder problem added in Session 5.

---

## Limitations

1. **Sample size is small** — 4 problems × 1 run each. Results could vary across runs due to LLM non-determinism (though `temperature=0` minimises this).
2. **Problems may be too easy** — all problems solved on first attempt means we're not measuring the retry loop's effectiveness, which is the most interesting part of the system.
3. **Single model** — only tested on `llama3.1`. Results may differ on `mistral` or `gemma2`.

---

## Next Steps

- [ ] Add harder problem (Session 5) to stress-test the retry loop
- [ ] Re-run benchmark with harder problem to see if strategy differences emerge
- [ ] Test on `mistral` and `gemma2` to see if findings generalise across models
- [ ] Increase runs per problem from 1 to 3 for statistical reliability

---

## Reproducing These Results

```bash
# From project root, with venv activated
python experiments/benchmark_strategies.py
```

Results are saved to `experiments/results/benchmark_results.json`.

Model: `llama3.1` | Hardware: Apple M1 Pro (16GB) | Date: May 2026
