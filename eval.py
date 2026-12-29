"""Run the tests.json eval against an already-running OpenAI-compatible
inference endpoint and report what it cost, in time and electricity.

PERSONAL STUDIES ONLY. This is a mini-code-benchmark demo for general
usefulness in one domain. It is not a benchmark for consumption, produces
no scores for publication, and results are not comparable across setups.

Config (default: eval_config.json). Only "base_url" and "model" required:

    {
      "base_url": "http://localhost:8000",
      "model": "your-model-id",
      "tests": "tests.json",
      "max_tokens": 8192,
      "temperature": 0.0,
      "power_w": 300,
      "price_per_kwh": 0.15,
      "hardware": null,
      "limit": null,
      "out": null
    }

Grading here is deterministic only: execute code, exact match,
substring/keyword checks. An optional second step, inspector.py,
reviews the saved results with a different model and scores every
answer 0.0-1.0.

Cost per task = elapsed_seconds * power_w / 3_600_000 * price_per_kwh
(electricity only; no hardware amortisation).
Intelligence Index = 100 * difficulty-weighted pass rate
(easy=1, medium=2, hard=3). Output is written to a timestamped
eval_results_YYYYMMDD_HHMMSS.json unless "out" is set.
"""

import argparse
import json
import os
import re
import subprocess
import sys
import urllib.error
import urllib.request
from collections import defaultdict
from datetime import datetime, timezone
from statistics import mean, median
from time import perf_counter

REQUIRED = ("base_url", "model")
DEFAULTS = {
    "tests": "tests.json",
    "max_tokens": 8192,
    "temperature": 0.0,
    "power_w": 300,
    "price_per_kwh": 0.15,
    "hardware": None,
    "limit": None,
    "out": None,
}
WEIGHT = {"easy": 1, "medium": 2, "hard": 3}
DISCLAIMER = "Personal studies only - not a benchmark for consumption or comparison."


def fail(message: str, *, config_error: bool = True) -> SystemExit:
    print(f"error: {message}", file=sys.stderr)
    if config_error:
        print(
            "\nCreate a config file (default: eval_config.json) like:\n"
            '  {"base_url": "http://localhost:8000", "model": "your-model-id"}\n'
            "Optional keys: tests, max_tokens, temperature, power_w,\n"
            "price_per_kwh, hardware, limit, out.\n"
            "The endpoint must already be running;\n"
            "this script never starts one.",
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
    if not isinstance(cfg["power_w"], (int, float)) or cfg["power_w"] <= 0:
        raise fail("config 'power_w' must be a positive number")
    if not isinstance(cfg["price_per_kwh"], (int, float)) or cfg["price_per_kwh"] < 0:
        raise fail("config 'price_per_kwh' must be a non-negative number")
    if cfg["limit"] is not None and (
        not isinstance(cfg["limit"], int) or cfg["limit"] < 1
    ):
        raise fail("config 'limit' must be null or a positive integer")
    return cfg


def load_tests(path: str) -> list[dict]:
    try:
        with open(path) as f:
            tests = json.load(f)
    except FileNotFoundError:
        raise fail(f"tests file not found: {path}")
    except json.JSONDecodeError as e:
        raise fail(f"tests file is not valid JSON ({path}): {e}")
    if not isinstance(tests, list) or not tests:
        raise fail(f"tests file must contain a non-empty JSON array: {path}")
    for t in tests:
        if not all(k in t for k in ("id", "category", "difficulty", "prompt", "check")):
            raise fail(f"test entry missing required fields: {t!r}")
        if t["difficulty"] not in WEIGHT or t["check"].get("type") not in (
            "python",
            "exact",
            "contains",
            "keywords",
        ):
            raise fail(f"test {t['id']} has unknown difficulty or check type")
    return tests


def call(
    cfg: dict, prompt: str, *, max_tokens: int | None = None
) -> tuple[str, float, int | None]:
    payload = json.dumps(
        {
            "model": cfg["model"],
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens if max_tokens is not None else cfg["max_tokens"],
            "temperature": cfg["temperature"],
        }
    ).encode()
    req = urllib.request.Request(
        f"{cfg['base_url']}/v1/chat/completions", data=payload, method="POST"
    )
    req.add_header("Content-Type", "application/json")
    if api_key := os.environ.get("OPENAI_API_KEY"):
        req.add_header("Authorization", f"Bearer {api_key}")
    start = perf_counter()
    try:
        with urllib.request.urlopen(req) as resp:
            body = json.load(resp)
    except urllib.error.URLError as e:
        raise fail(
            f"could not reach endpoint {cfg['base_url']}: {e}\n"
            "Start your inference engine first, then re-run.",
            config_error=False,
        )
    elapsed = perf_counter() - start
    try:
        msg = body["choices"][0]["message"]
        # Reasoning models leave "content" empty until thinking finishes.
        text = msg.get("content") or msg.get("reasoning_content") or ""
        tokens = body.get("usage", {}).get("completion_tokens")
    except (KeyError, IndexError, TypeError):
        raise fail(
            f"unexpected response from {cfg['base_url']}: {body!r}", config_error=False
        )
    return text, elapsed, tokens


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", s.strip().lower().strip(".,;!?\"'")).strip()


def grade(test: dict, text: str) -> tuple[bool, str]:
    check = test["check"]
    if check["type"] == "python":
        m = re.search(r"```python(.*?)```", text, re.S)
        if not m:
            return False, "no ```python block found"
        try:
            r = subprocess.run(
                [sys.executable, "-c", m.group(1)],
                capture_output=True,
                text=True,
                timeout=5,
            )
        except subprocess.TimeoutExpired:
            return False, "code timed out (5s)"
        ok = r.stdout.strip() == check["expected_stdout"].strip()
        return ok, f"stdout={r.stdout.strip()!r} expected={check['expected_stdout']!r}"
    if check["type"] == "exact":
        lines = [ln for ln in text.splitlines() if ln.strip()]
        return (bool(lines) and _norm(lines[-1]) == _norm(check["value"])), (
            f"last line={lines[-1]!r} expected={check['value']!r}" if lines else "empty"
        )
    if check["type"] == "contains":
        return check["value"].lower() in text.lower(), f"missing {check['value']!r}"
    missing = [k for k in check["all"] if k.lower() not in text.lower()]
    return (
        not missing,
        f"missing keywords: {missing}" if missing else "all keywords present",
    )


def _agg(records: list[dict]) -> dict:
    def split(passed: bool) -> list[dict]:
        return [r for r in records if r["passed"] is passed]

    def tokens(rs: list[dict]) -> dict:
        vals = [r["completion_tokens"] for r in rs if r["completion_tokens"]]
        return {
            "mean": round(mean(vals), 1) if vals else None,
            "median": median(vals) if vals else None,
        }

    correct, wrong = split(True), split(False)
    idx = (
        100
        * sum(WEIGHT[r["difficulty"]] for r in correct)
        / max(1, sum(WEIGHT[r["difficulty"]] for r in records))
    )
    return {
        "n": len(records),
        "passed": len(correct),
        "intelligence_index": round(idx, 1),
        "tokens_correct": tokens(correct),
        "tokens_incorrect": tokens(wrong),
        "tok_s_mean": round(mean([r["tok_s"] for r in records if r["tok_s"]]), 1)
        if any(r["tok_s"] for r in records)
        else None,
        "minutes_mean": round(mean([r["elapsed_s"] / 60 for r in records]), 4),
        "cost_total": round(sum(r["cost"] for r in records), 6),
        "cost_per_task": round(mean([r["cost"] for r in records]), 6)
        if records
        else None,
        "cost_per_correct": round(sum(r["cost"] for r in records) / len(correct), 6)
        if correct
        else None,
    }


def render(cfg: dict, summary: dict, when: datetime) -> None:
    o = summary["overall"]
    print(f"\n=== mini-code-benchmark eval (personal studies only) ===")
    print()
    print(f"date: {when.strftime('%Y-%m-%d %H:%M')}")
    print(f"model: {cfg['model']}")
    print(f"endpoint: {cfg['base_url']}")
    if cfg.get("hardware"):
        print(f"hardware: {cfg['hardware']}")
    print(f"power: {cfg['power_w']}W")
    print(f"price: {cfg['price_per_kwh']}/kWh  (electricity only)")
    print(f"overall: {o['passed']}/{o['n']} correct")
    print(f"Intelligence Index {o['intelligence_index']}")
    print(
        f"tokens correct mean={o['tokens_correct']['mean']} median={o['tokens_correct']['median']}"
    )
    print(
        f"tokens incorrect mean={o['tokens_incorrect']['mean']} median={o['tokens_incorrect']['median']}"
    )
    print(f"mean tok/s: {o['tok_s_mean']}")
    print(f"mean time: {o['minutes_mean']} min/task")
    print(
        f"cost: {o['cost_total']} total, {o['cost_per_task']}/task, "
        f"{o['cost_per_correct']}/correct"
    )
    print("\nby category (Intelligence Index vs cost per task):")
    for cat, a in sorted(
        summary["by_category"].items(), key=lambda kv: -kv[1]["intelligence_index"]
    ):
        print(
            f"  {cat:12} {a['passed']:>2}/{a['n']:<2} index {a['intelligence_index']:>5}  "
            f"{a['cost_per_task']:.6f}/task  {a['cost_per_correct']}/correct"
        )
    print("\nIntelligence Index by category:")
    for cat, a in sorted(
        summary["by_category"].items(), key=lambda kv: -kv[1]["intelligence_index"]
    ):
        print(
            f"  {cat:12} {'#' * round(a['intelligence_index'] / 2):50} {a['intelligence_index']}"
        )
    # ASCII scatter: x = cost per task, y = Intelligence Index.
    cats = sorted(summary["by_category"].items())
    max_cost = max(a["cost_per_task"] or 0 for _, a in cats) or 1
    print("\nIntelligence Index vs cost per task (one dot per category):")
    print("  index ^")
    for row in range(100, -1, -10):
        line = [" "] * 50
        for cat, a in cats:
            if row - 5 <= a["intelligence_index"] < row + 5:
                x = min(49, int((a["cost_per_task"] or 0) / max_cost * 49))
                line[x] = cat[0].upper()
        print(f"  {row:>3} |{''.join(line)}|")
    print("       +--------------------------------------------------> cost/task")
    print("       (legend: P=programming C=computer science S=systems A=architecture)")
    print()
    print(DISCLAIMER)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="eval_config.json")
    cfg = load_config(parser.parse_args().config)
    tests = load_tests(cfg["tests"])
    if cfg["limit"]:
        tests = tests[: cfg["limit"]]

    records = []
    for i, test in enumerate(tests, 1):
        text, elapsed, tokens = call(cfg, test["prompt"])
        passed, detail = grade(test, text)
        tok_s = round(tokens / elapsed, 1) if tokens else None
        cost = round(elapsed * cfg["power_w"] / 3_600_000 * cfg["price_per_kwh"], 6)
        records.append(
            {
                "id": test["id"],
                "category": test["category"],
                "difficulty": test["difficulty"],
                "passed": passed,
                "deterministic_passed": passed,
                "detail": detail,
                "prompt": test["prompt"],
                "check": test["check"],
                "completion": text,
                "elapsed_s": round(elapsed, 3),
                "minutes": round(elapsed / 60, 4),
                "completion_tokens": tokens,
                "tok_s": tok_s,
                "cost": cost,
            }
        )
        print(
            f"[{i}/{len(tests)}] {'PASS' if passed else 'FAIL'} {test['id']} "
            f"{tokens} tok  {elapsed:.1f}s  cost {cost:.6f}",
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
    out = cfg["out"] or f"eval_results_{when.strftime('%Y%m%d_%H%M%S')}.json"
    with open(out, "w") as f:
        json.dump(
            {
                "disclaimer": DISCLAIMER,
                "generated_at": when.astimezone(timezone.utc).isoformat(),
                "config": cfg,
                "definitions": {
                    "intelligence_index": "100 * difficulty-weighted pass rate (easy=1, medium=2, hard=3)",
                    "cost": "elapsed_seconds * power_w / 3_600_000 * price_per_kwh (electricity only)",
                    "grading": "deterministic only in this step; run inspector.py with a different model for an independent second opinion",
                },
                "summary": summary,
                "results": records,
            },
            f,
            indent=2,
        )
    print(f"wrote {out}")
    render(cfg, summary, when)


if __name__ == "__main__":
    main()
