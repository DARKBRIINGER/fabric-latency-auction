#!/usr/bin/env python3
"""
compare_models.py — CONTRIBUTION (new feature)

Run ONE job pool through the bid agent against MULTIPLE backends/models and
print a side-by-side comparison. This turns the agent into a small evaluation
harness for cross-model bidding behaviour.

Usage:
    python tools/compare_models.py --profile profile.json --jobs jobs.json \
        --configs ollama:mistral ollama:llama3.2:1b
"""
import argparse
import json
import os
import statistics
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
AGENT = HERE / "bid_agent.py"


def run_config(backend, model, profile, jobs, out):
    env = dict(os.environ)
    if model:
        env["LLM_MODEL"] = model
    subprocess.run(
        [sys.executable, str(AGENT), "--agent-id", "cmp",
         "--profile", str(profile), "--jobs", str(jobs),
         "--backend", backend, "--out", str(out)],
        env=env, check=True, capture_output=True)
    return json.loads(Path(out).read_text())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", required=True)
    ap.add_argument("--jobs", required=True)
    ap.add_argument("--configs", nargs="+", required=True,
                    help="backend[:model] pairs, e.g. ollama:mistral openai:gpt-4o-mini")
    ap.add_argument("--outdir", default="cmp_out")
    args = ap.parse_args()
    Path(args.outdir).mkdir(exist_ok=True)

    rows = []
    for cfg in args.configs:
        backend, _, model = cfg.partition(":")
        print("== running " + cfg + " ==", file=sys.stderr)
        res = run_config(backend, model, args.profile, args.jobs,
                         Path(args.outdir) / (cfg.replace(":", "_") + ".json"))
        bids = res["bids"]
        scores = [b["score"] for b in bids]
        rows.append({
            "config": cfg,
            "jobs": len(bids),
            "llm": res["summary"]["llm"],
            "fallback": res["summary"]["fallback"],
            "mean_score": round(statistics.mean(scores), 1) if scores else 0.0,
            "mean_latency_s": res["summary"]["mean_reasoning_time"],
        })

    print("\n=== MODEL COMPARISON ===")
    cols = ["config", "jobs", "llm", "fallback", "mean_score", "mean_latency_s"]
    print("\t".join(cols))
    for r in rows:
        print("\t".join(str(r[c]) for c in cols))


if __name__ == "__main__":
    main()