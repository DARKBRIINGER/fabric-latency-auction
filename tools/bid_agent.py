#!/usr/bin/env python3
"""
bid_agent.py — one SWARM-style scheduling agent, built with PydanticAI.

This is the program that runs ON EACH AGENT VM. It is a stand-alone version of
SWARM's `LlmBidder` (swarm/agents/llm/llm_bidder.py): the agent is handed a
pool of jobs and, for every job, asks a language model "how good a fit is
THIS job for ME?" — and gets back a *structured* answer, not prose.

What it demonstrates
--------------------
1. Structured output with PydanticAI. `Bid` is an ordinary Pydantic model
   (score 0..100 + one-sentence explanation). Passing it as the Agent's
   `output_type` makes PydanticAI constrain and validate the model's reply,
   retrying automatically if the reply does not fit the schema. The caller
   never parses JSON by hand.
2. Provider-agnostic endpoints. The model is reached through an
   OpenAI-compatible `/v1` API — by default the FABRIC LLM gateway — via
   `OpenAIChatModel(..., provider=OpenAIProvider(base_url=..., api_key=...))`.
   Point it at vLLM, Ollama or LiteLLM by changing LLM_BASE_URL. No code change.
3. Decentralised scoring. Each agent scores independently, with only its own
   resource profile as context. There is no shared cost matrix and no central
   model of the fleet — that is the SWARM design.
4. Graceful degradation. If the model call fails (endpoint down, timeout,
   schema never satisfied) the agent falls back to an analytic cost function
   and bids anyway. SWARM logs this as LLM_COST_FALLBACK; here `source` is
   set to "fallback". It never blocks, it never drops the job.

Usage (the lifecycle script runs this for you):
    bid_agent.py --agent-id agent-1 --profile profile.json --jobs jobs.json [--out bids.json]
    bid_agent.py --agent-id agent-1 --selftest          # one tiny call, prints JSON, exit 0/1

Configuration comes from environment variables (or an env file, default
~/pydantic-agent/agent.env, written by the weave):
    LLM_BASE_URL       OpenAI-compatible endpoint, e.g. https://ai.fabric-testbed.net/v1
    LLM_MODEL          model id, e.g. gpt-oss-20b
    LLM_API_KEY        bearer key
    LLM_NATIVE_OUTPUT  "1" to use the provider's JSON-schema mode instead of tool calls
                       (helps small local models that emit malformed tool arguments)
    LLM_TIMEOUT        seconds per model call before giving up and falling back (default 30)
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import re
import subprocess
import time
from pathlib import Path
from typing import Any, Dict, List

from pydantic import BaseModel, Field
from pydantic_ai import Agent, ModelSettings, NativeOutput
from pydantic_ai.models.openai import OpenAIChatModel
from pydantic_ai.providers.openai import OpenAIProvider
from openai import AsyncOpenAI


# --------------------------------------------------------------------------
# 1. The structured output. This IS the contract with the language model.
# --------------------------------------------------------------------------
class Bid(BaseModel):
    """A scheduling bid: how well does this job fit this agent?"""
    score: float = Field(ge=0.0, le=100.0,
                         description="Fit of the job for this agent, 0 (unsuitable) to 100 (ideal)")
    explanation: str = Field(default="",
                             description="One sentence naming the deciding factor")


# The same instructions SWARM gives its LLM coordinators (config_swarm_multi.yml, llm.prompts.cost),
# minus the peer-context clause — this demo scores each job in isolation.
SYSTEM_PROMPT = """You are one agent in a decentralised job scheduler. You will be shown one JOB
and the resource state of one AGENT (yourself). Score how well the job fits this agent:
higher = better fit, 0-100.

Consider, in order:
1. Feasibility: if the job needs more cores, RAM, disk or GPUs than the agent has, score near 0.
2. Resource headroom: prefer leaving spare capacity; a job that fills the agent completely is a poor fit.
3. Data locality: if the job lists data_in/data_out on a DTN, a much better fit if the agent has that DTN.
4. Current load: the agent's `load` (0-1) is how busy it already is; busier = lower score.
5. Execution time: long wall_time jobs on an already loaded agent score lower.

Return the score and a one-sentence explanation of the deciding factor."""

# --------------------------------------------------------------------------
# 1b. CONTRIBUTION: named backend presets.
#     Lets the agent target FABRIC, OpenAI, or a local Ollama with one flag,
#     instead of hand-setting LLM_BASE_URL/LLM_MODEL/LLM_API_KEY. The "ollama"
#     preset enables fully offline, zero-cost operation.
# --------------------------------------------------------------------------
BACKENDS = {
    "fabric": {"LLM_BASE_URL": "https://ai.fabric-testbed.net/v1", "LLM_MODEL": "gpt-oss-20b"},
    "openai": {"LLM_BASE_URL": "https://api.openai.com/v1", "LLM_MODEL": "gpt-4o-mini"},
    "ollama": {"LLM_BASE_URL": "http://localhost:11434/v1", "LLM_MODEL": "mistral",
               "LLM_NATIVE_OUTPUT": "1", "LLM_API_KEY": "ollama"},
}


def apply_backend(name):
    """Fill unset env vars from a named preset; explicit env vars still win."""
    preset = BACKENDS.get(name)
    if preset is None:
        sys.exit("ERROR: unknown backend '" + name + "'. Choose from: " + ", ".join(BACKENDS))
    for key, value in preset.items():
        os.environ.setdefault(key, value)

def load_env_file(path: Path) -> None:
    """Load KEY=VALUE lines into os.environ (existing variables win)."""
    if not path.is_file():
        return
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ[key.strip()] = value.strip().strip('"')


# --------------------------------------------------------------------------
# 2. Building the PydanticAI agent.
# --------------------------------------------------------------------------
def load_peers(path):
    """agent-id -> ip map written by the experiment driver."""
    try:
        return json.loads(Path(path).read_text())
    except Exception:
        return {}


def measure_rtt(ip):
    """Mean RTT in ms to a peer. Returns -1 on failure."""
    try:
        out = subprocess.run(["ping", "-c", "3", "-W", "2", ip],
                             capture_output=True, text=True, timeout=8).stdout
        m = re.search(r"rtt min/avg/max/mdev = [\d.]+/([\d.]+)/", out)
        return float(m.group(1)) if m else -1.0
    except Exception:
        return -1.0


def latency_penalty(rtt_ms):
    """Score points removed for a cross-site job. 0 when RTT unknown."""
    if rtt_ms < 0:
        return 0.0
    return min(40.0, rtt_ms * float(os.environ.get("LATENCY_K", "0.5")))


def build_agent() -> Agent[None, Bid]:
    base_url = os.environ.get("LLM_BASE_URL", "https://ai.fabric-testbed.net/v1").rstrip("/")
    model_name = os.environ.get("LLM_MODEL", "gpt-oss-20b")
    api_key = os.environ.get("LLM_API_KEY") or os.environ.get("OPENAI_API_KEY") or ""
    if not api_key:
        sys.exit("ERROR: LLM_API_KEY (or OPENAI_API_KEY) is not set")

    # OpenAIProvider speaks the OpenAI wire protocol to ANY compatible server.
    # This is the line that points the agent at the FABRIC LLM gateway. We hand it our own
    # client so the per-call timeout and retry budget are explicit: in a per-job scheduling
    # loop a bid that takes a minute is worse than no bid — better to time out and fall back.
    timeout = float(os.environ.get("LLM_TIMEOUT", "30"))
    client = AsyncOpenAI(base_url=base_url, api_key=api_key, timeout=timeout, max_retries=1)
    provider = OpenAIProvider(openai_client=client)
    model = OpenAIChatModel(model_name, provider=provider)

    # Default: PydanticAI asks the model to "call a tool" whose arguments are the Bid
    # schema — reliable on the gateway models. NativeOutput switches to the server's
    # JSON-schema response mode, which small local models follow more faithfully.
    output_type = NativeOutput(Bid) if os.environ.get("LLM_NATIVE_OUTPUT") == "1" else Bid

    return Agent(
        model,
        output_type=output_type,
        system_prompt=SYSTEM_PROMPT,
        retries=2,            # re-ask up to twice if the reply does not validate as a Bid
    )


def llm_bid(agent: Agent[None, Bid], job: Dict[str, Any], profile: Dict[str, Any],
            temperature: float, rtt_ms: float = -1.0) -> Bid:
    """One scoring call: the ⟨job, agent⟩ pair goes in, a validated Bid comes out."""
    lat = "unknown" if rtt_ms < 0 else f"{rtt_ms:.1f} ms"
    prompt = (f"JOB:{json.dumps(job, separators=(',', ':'))}\n"
              f"AGENT:{json.dumps(profile, separators=(',', ':'))}\n"
              f"NETWORK_RTT_TO_DATA:{lat}")
    result = agent.run_sync(prompt, model_settings=ModelSettings(temperature=temperature))
    return result.output      # already a Bid — validated against the schema


# --------------------------------------------------------------------------
# 3. The analytic fallback — SWARM's rule-based cost model, simplified.
# --------------------------------------------------------------------------
WEIGHTS = {"core": 0.4, "ram": 0.3, "disk": 0.1, "gpu": 0.2}


def analytic_bid(job: Dict[str, Any], profile: Dict[str, Any]) -> Bid:
    need, have = job["capacities"], profile["capacities"]
    for res in WEIGHTS:
        if need.get(res, 0) > have.get(res, 0):
            return Bid(score=0.0, explanation=f"fallback: infeasible — needs {need[res]} {res}, agent has {have.get(res, 0)}")
    utilisation = sum(WEIGHTS[r] * need.get(r, 0) / have[r] for r in WEIGHTS if have.get(r, 0) > 0)
    score = 100.0 * (1.0 - utilisation) * (1.0 - 0.5 * profile.get("load", 0.0))
    reason = "fallback: analytic headroom"
    wanted_dtns = {d["name"] for d in job.get("data_in", []) + job.get("data_out", [])}
    if wanted_dtns:
        mine = {d["name"] for d in profile.get("dtns", [])}
        if wanted_dtns <= mine:
            reason = "fallback: job's DTN is attached to this agent"
        else:
            score *= 0.5
            reason = "fallback: job needs a DTN this agent lacks"
    if job.get("wall_time", 0) > 60:
        score -= 10.0
    return Bid(score=round(max(0.0, min(100.0, score)), 1), explanation=reason)


# --------------------------------------------------------------------------
# 4. Main loop: score every job, LLM first, fallback if it fails.
# --------------------------------------------------------------------------
def score_jobs(agent_id: str, profile: Dict[str, Any], jobs: List[Dict[str, Any]],
               temperature: float, latency_aware: bool = False,
               peers: Dict[str, str] = None) -> Dict[str, Any]:
    agent = build_agent()
    peers = peers or {}
    bids: List[Dict[str, Any]] = []
    for job in jobs:
        rtt_ms = -1.0
        if latency_aware:
            home = job.get("data_home")
            ip = peers.get(home) if home else None
            if ip:
                rtt_ms = measure_rtt(ip)
        t0 = time.perf_counter()
        try:
            bid, source, error = llm_bid(agent, job, profile, temperature, rtt_ms), "llm", ""
        except Exception as exc:  # endpoint down, timeout, schema never satisfied...
            bid, source, error = analytic_bid(job, profile), "fallback", f"{type(exc).__name__}: {exc}"[:160]
        if latency_aware:
            pen = latency_penalty(rtt_ms)
            if pen:
                bid = Bid(score=round(max(0.0, bid.score - pen), 1),
                          explanation=(bid.explanation[:110] + f" [rtt {rtt_ms:.0f}ms -{pen:.0f}]"))
        elapsed = time.perf_counter() - t0
        print(f"[{agent_id}] {job['id']:<7} {job['type']:<10} score={bid.score:5.1f}  ({source}, {elapsed:.1f}s)"
              + (f"  {error}" if error else ""), file=sys.stderr, flush=True)
        bids.append({"job_id": job["id"], "agent_id": agent_id, "score": bid.score,
                     "explanation": bid.explanation[:160], "reasoning_time": round(elapsed, 3),
                     "source": source, "error": error, "rtt_ms": rtt_ms})
    n_llm = sum(1 for b in bids if b["source"] == "llm")
    return {
        "agent_id": agent_id,
        "model": os.environ.get("LLM_MODEL", "gpt-oss-20b"),
        "endpoint": os.environ.get("LLM_BASE_URL", ""),
        "latency_aware": latency_aware,
        "bids": bids,
        "summary": {"jobs": len(bids), "llm": n_llm, "fallback": len(bids) - n_llm,
                    "mean_reasoning_time": round(sum(b["reasoning_time"] for b in bids) / max(1, len(bids)), 3),
                    "mean_rtt_ms": round(sum(b["rtt_ms"] for b in bids if b["rtt_ms"] >= 0) / max(1, sum(1 for b in bids if b["rtt_ms"] >= 0)), 1)},
    }


def selftest(agent_id: str) -> int:
    """One tiny scoring call to prove the endpoint answers with a valid Bid."""
    job = {"id": "selftest", "type": "cpu_bound", "wall_time": 5,
           "capacities": {"core": 2, "ram": 4, "disk": 10, "gpu": 0}, "data_in": [], "data_out": []}
    profile = {"agent_id": agent_id, "load": 0.1, "capacities": {"core": 8, "ram": 32, "disk": 200, "gpu": 0}, "dtns": []}
    t0 = time.perf_counter()
    try:
        bid = llm_bid(build_agent(), job, profile, 0.0)
        print(json.dumps({"ok": True, "model": os.environ.get("LLM_MODEL"), "score": bid.score,
                          "latency": round(time.perf_counter() - t0, 2), "explanation": bid.explanation[:120]}))
        return 0
    except Exception as exc:
        print(json.dumps({"ok": False, "error": f"{type(exc).__name__}: {exc}"[:200],
                          "latency": round(time.perf_counter() - t0, 2)}))
        return 1


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--agent-id", required=True)
    ap.add_argument("--profile", help="JSON file with this agent's advertised resources")
    ap.add_argument("--jobs", help="JSON file with the job pool (list)")
    ap.add_argument("--out", help="write the result JSON here instead of stdout")
    ap.add_argument("--env-file", default=str(Path.home() / "pydantic-agent" / "agent.env"))
    ap.add_argument("--temperature", type=float, default=0.1)
    ap.add_argument("--latency-aware", action="store_true")
    ap.add_argument("--peers", default=str(Path.home() / "pydantic-agent" / "peers.json"))
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--backend", choices=sorted(BACKENDS), help="named endpoint preset: fabric/openai/ollama")
    args = ap.parse_args()

    load_env_file(Path(args.env_file))
    if os.environ.get("LATENCY_AWARE") == "1":
        args.latency_aware = True
    if args.backend:
        apply_backend(args.backend)
    if args.selftest:
        return selftest(args.agent_id)
    if not (args.profile and args.jobs):
        ap.error("--profile and --jobs are required unless --selftest")

    profile = json.loads(Path(args.profile).read_text())
    jobs = json.loads(Path(args.jobs).read_text())
    peers = load_peers(args.peers) if args.latency_aware else {}
    result = score_jobs(args.agent_id, profile, jobs, args.temperature,
                        latency_aware=args.latency_aware, peers=peers)
    text = json.dumps(result)
    if args.out:
        Path(args.out).write_text(text)
    else:
        print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
