"""Optional second step: review a saved eval_results file with a
*different* model. The model under test never grades itself.

Run eval.py first (deterministic grading only), then, when the GPU is
free or against a third-party API, run:

    python inspector.py --results eval_results_20261229_194017.json

Config (default: inspector_config.json). Only "base_url" and "model"
required — point them at a different model than the eval used:

    {
      "base_url": "http://localhost:8000",
      "model": "inspector-model-id",
      "tests": "tests.json",
      "max_tokens": 2048,
      "temperature": 0.0,
      "out": null
    }

The inspector scores every answer 0.0-1.0. For substring/keyword
checks its score (>= 0.5) is the final verdict; for code and exact
answers, execution/match stays ground truth and the inspector is an
audit flag. The source results file is never modified; a new
inspected_eval_results_YYYYMMDD_HHMMSS.json is written.
"""

import argparse
import json
import re
import sys
from collections import defaultdict
from datetime import datetime, timezone

from eval import _agg, call

REQUIRED = ("base_url", "model")
DEFAULTS = {
    "tests": "tests.json",
    "max_tokens": 2048,
    "temperature": 0.0,
    "out": None,
}
DISCLAIMER = "Personal studies only — not a benchmark for consumption or comparison."


def fail(message: str) -> SystemExit:
    print(f"error: {message}", file=sys.stderr)
    print(
        "\nCreate a config file (default: inspector_config.json) like:\n"
        '  {"base_url": "http://localhost:8000", "model": "inspector-model-id"}\n'
        "Optional keys: tests, max_tokens, temperature, out.\n"
        "Use a different model than the one under test.",
        file=sys.stderr,
    )
    return SystemExit(1)


def load_config(path: str) -> dict:
    try:
        with open(path) as f:
            cfg = json.load(f)
    except FileNotFoundError:
        raise fail(f"config file not found: {path}")
    except json.JSONDecodeError as e:
        raise fail(f"config file is not valid JSON ({path}): {e}")
    if not isinstance(cfg, dict):
        raise fail(f"config file must contain a JSON object: {path}")
    missing = [
        k for k in REQUIRED if not isinstance(cfg.get(k), str) or not cfg[k].strip()
    ]
    if missing:
        raise fail(f"missing required config key(s): {', '.join(missing)}")
    cfg = {**DEFAULTS, **cfg}
    cfg["base_url"] = cfg["base_url"].rstrip("/")
    if not isinstance(cfg["max_tokens"], int) or cfg["max_tokens"] < 1:
        raise fail("config 'max_tokens' must be a positive integer")
    return cfg


def _criteria(check: dict) -> str:
    if check["type"] == "python":
        return f"Running the code must print exactly: {check['expected_stdout']!r}"
    if check["type"] == "exact":
        return f"The final answer must be exactly: {check['value']!r}"
    if check["type"] == "contains":
        return f"The answer must include: {check['value']!r}"
    return f"The answer must mention all of: {check['all']}"


def inspect_one(cfg: dict, record: dict) -> tuple[float | None, str, float, int | None]:
    prompt = (
        "You are an inspector grading one answer for a personal study eval.\n"
        f"Question: {record['prompt']}\n"
        f"Expected criteria: {_criteria(record['check'])}\n"
        f"Model answer (judge the final answer; reasoning may precede it):\n"
        f"{record['completion'][-3000:]}\n"
        "Score correctness 0.0-1.0: 1.0 fully correct, 0.5 partially "
        "correct, 0.0 wrong or missing. Reply with only a JSON object: "
        '{"score": <number>, "reason": "<short reason>"}'
    )
    reply, elapsed, tokens = call(cfg, prompt, max_tokens=cfg["max_tokens"])
    # Reasoning may contain brace pairs; take the last block that parses
    # as a verdict.
    for block in reversed(re.findall(r"\{[^{}]*\}", reply, re.S)):
        try:
            data = json.loads(block)
            score = max(0.0, min(1.0, float(data["score"])))
            return score, str(data.get("reason", "")), elapsed, tokens
        except (json.JSONDecodeError, KeyError, TypeError, ValueError):
            continue
    return None, "unparseable inspector reply", elapsed, tokens


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", required=True, help="eval_results file to review")
    parser.add_argument("--config", default="inspector_config.json")
    args = parser.parse_args()
    cfg = load_config(args.config)

    try:
        with open(args.results) as f:
            source = json.load(f)
    except FileNotFoundError:
        raise fail(f"results file not found: {args.results}")
    records = source.get("results")
    if not isinstance(records, list) or not records:
        raise fail(
            f"results file has no 'results' array: {args.results}"
        )

    for i, record in enumerate(records, 1):
        det = record.get("deterministic_passed", record["passed"])
        score, reason, insp_elapsed, insp_tokens = inspect_one(cfg, record)
        if record["check"]["type"] in ("python", "exact"):
            passed = det
            agrees = score is not None and (score >= 0.5) == det
        else:
            passed = score >= 0.5 if score is not None else det
            agrees = None
        record.update(
            {
                "deterministic_passed": det,
                "passed": passed,
                "inspector_score": score,
                "inspector_reason": reason,
                "inspector_agrees": agrees,
                "inspector_elapsed_s": round(insp_elapsed, 3),
                "inspector_tokens": insp_tokens,
            }
        )
        print(
            f"[{i}/{len(records)}] {'PASS' if passed else 'FAIL'} {record['id']} "
            f"inspector={score} det={det}",
            flush=True,
        )

    by_cat: dict[str, list[dict]] = defaultdict(list)
    for r in records:
        by_cat[r["category"]].append(r)
    summary = {
        "overall": _agg(records),
        "by_category": {k: _agg(v) for k, v in sorted(by_cat.items())},
    }
    when = datetime.now()
    out = cfg["out"] or f"inspected_eval_results_{when.strftime('%Y%m%d_%H%M%S')}.json"
    with open(out, "w") as f:
        json.dump(
            {
                "disclaimer": DISCLAIMER,
                "generated_at": when.astimezone(timezone.utc).isoformat(),
                "source_results": args.results,
                "inspector_config": cfg,
                "definitions": {
                    "intelligence_index": "100 * difficulty-weighted pass rate (easy=1, medium=2, hard=3)",
                    "grading": "deterministic (eval.py) plus independent inspector; inspector decides substring/keyword checks, execution decides code/exact",
                },
                "summary": summary,
                "results": records,
            },
            f,
            indent=2,
        )
    o = summary["overall"]
    print(f"\nwrote {out}")
    print(
        f"inspected: {o['passed']}/{o['n']} correct  Intelligence Index {o['intelligence_index']}"
    )
    print(f"{DISCLAIMER}")


if __name__ == "__main__":
    main()
