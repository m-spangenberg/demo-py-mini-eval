# mini-eval

A small LLM evaluation demo for gauging a model's general usefulness for programming, computer science, systems, and architecture work. Purely for personal learning and testing local models; not a benchmark.

## Usage

Create `eval_config.json` (only `base_url` and `model` are required):

```json
{
  "base_url": "http://localhost:8000",
  "model": "your-model-id"
}
```

Optional keys: `tests` ("tests.json"), `max_tokens` (8192), `temperature` (0.0), `power_w` (300), `price_per_kwh` (0.15), `hardware` (null), `limit` (null = all 100; set e.g. 5 for a quick sample), `out` (timestamped `eval_results_YYYYMMDD_HHMMSS.json` when unset).

```bash
python eval.py  # uses ./eval_config.json
python eval.py --config other.json
```

If the config or tests file is missing or incomplete, the script prints the expected format and exits.

## Categories

- **programming** (40) - write working Python, compute exact answers
- **computer science** (25) - algorithms and data-structure theory
- **systems** (20) - operating systems, memory, networking
- **architecture** (15) - distributed systems and design patterns

## Grading

`eval.py` grades deterministically only: execute extracted Python code, exact final-answer match, required substrings, keyword coverage. The optional second step uses `inspector.py` to review a saved results file with a different model, scoring every answer 0.0–1.0 against the question and expected criteria.

```bash
python inspector.py --results eval_results_20261229_194017.json
# uses ./inspector_config.json (base_url + model of the inspector)
```

## What it tracks

Per task and in aggregate, split by correct vs incorrect:

- tokens produced, tokens/s, inference time in minutes
- cost per task: electricity only
- Intelligence Index: easy = 1, medium = 2, hard = 3
