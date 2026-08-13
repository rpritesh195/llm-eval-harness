# LLM Evaluation Harness
A from-scratch harness to evaluate LLM systems with pluggable scorers (exact match, keyword recall, embedding similarity, LLM-as-judge) and a regression gate that fails CI on quality drops — runs fully offline.

## Why
Shipping prompt/model changes safely needs objective, repeatable eval + a gate that blocks regressions. This builds that loop from parts, no framework.

## Concepts
- **Scorers**: Pluggable metrics such as exact match, keyword recall, embedding similarity, and an LLM-as-judge that return a score between 0 and 1.
- **Composite Metric**: The overall mean of the per-scorer aggregate means.
- **Regression Gate**: Compares the composite metric of a candidate system against a baseline. If the candidate drops below the baseline, it fails the gate.

## How to run
- `python harness.py list` - Prints available systems and scorers.
- `python harness.py run --system baseline_v1` - Runs, evaluates, prints the report, and saves to `runs/`.
- `python harness.py gate --baseline baseline_v1 --candidate candidate_v2` - Runs the gate and exits with status 0 if it passes, or 1 if it fails (CI-usable).

Zero setup / no keys required! Runs completely offline.

## Honesty / Design Notes
- The **LLM-judge** is a deterministic offline stand-in by default (blends keyword + embedding sim) with a tiny deterministic jitter. The real judge path activates with `JUDGE_PROVIDER=openai`.
- The **embedding-similarity** scorer is a simple hashing bag-of-words algorithm in pure Python, not a trained model.

## Example Output
```text
# Evaluation Report: baseline_v1

## Aggregate Scores
| Metric | Score |
|---|---|
| exact_match | 0.000 |
| keyword_recall | 0.125 |
| embedding_similarity | 0.354 |
| llm_judge | 0.231 |
| composite | 0.177 |

Gate Result: PASS
Candidate (0.750) vs Baseline (0.177) | Delta = 0.573 >= 0.0
```

## Project Structure
- `.env.example`, `.gitignore`, `requirements.txt`, `LICENSE`
- `data/dataset.jsonl`: Synthetic test cases
- `systems.json`: Definitions of the systems under test
- `runner.py`: Logic for predicting on the dataset
- `scorers.py`: Implementations of various evaluation metrics
- `evaluator.py`: Computes scores across predictions
- `report.py`: Utilities for rendering reports and saving runs
- `gate.py`: Logic to block regressions
- `harness.py`: The main CLI entry point

## GitHub Actions Example
```yaml
name: CI Eval Gate
on: [pull_request]
jobs:
  evaluate:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v3
      - name: Run Regression Gate
        run: python harness.py gate --baseline baseline_v1 --candidate candidate_v2
```

## License
MIT License. Copyright (c) 2026 Ritesh Patel.
