# PydanticAI Agent Slice

> This file is the weave's specification. Edit it and ask LoomAI to
> "update the weave based on weave.md".

## Purpose

Show, on FABRIC, how **PydanticAI agents** are used in [SWARM](https://swarm-workflows.org/)'s
decentralised scheduler — and how to serve them from the **FABRIC LLM gateway**. Two parts:

1. **This weave builds the agent slice.** `AGENT_COUNT` VMs on FABNetv4, each turned into one
   autonomous agent (PydanticAI installed, `bid_agent.py` + endpoint settings uploaded, FABNet
   verified on the VM, endpoint checked, one self-test bid). It then monitors the slice. Stop
   **keeps** the slice by default (`KEEP_SLICE`); a later Run can adopt it (`REUSE_EXISTING`).
2. **`pydantic_agents.ipynb` runs the agents.** It finds the slice, hands every agent the same
   pool of jobs, collects their structured bids in parallel, shows the bid matrix / winners /
   LLM-vs-fallback / reasoning time, runs more rounds (own jobs, other models), and deletes the
   slice when you are done.

There is no scheduler process. Each agent reads a job, asks a language model for a *structured*
bid (`score 0..100` + one-sentence explanation), and falls back to an analytic cost function if
the model is unavailable. The highest bid wins the job. `tools/bid_agent.py` is a stand-alone,
~150-line version of SWARM's `LlmBidder` (`swarm/agents/llm/llm_bidder.py`); nothing else from
SWARM (Redis, gRPC, consensus) is installed — the point is the agent pattern.

## Topology

| Node | Count | Site | Resources | Network |
|------|-------|------|-----------|---------|
| `agent-1` … `agent-N` | `AGENT_COUNT` (default 3, max 8) | one site (`@agents`) | 2 cores · 8 GB · 10 GB · `default_ubuntu_22` | `NIC_Basic` → own FABNetv4 |

The VMs are identical. What differs is the **profile** each agent advertises to the
model — cycled over: `cpu-heavy` (32c/64G), `memory-heavy` (8c/512G), `gpu` (16c/128G/2 GPU),
`dtn-attached` (8c/32G + DTN `dtn4`). This mirrors SWARM's `agent_profiles.json`, which
lets a small testbed stand in for a heterogeneous fleet.

`weave.json` carries a 3-node topology for the *Load as draft* path; when you click
**Run**, `pydantic_agents.py` builds `AGENT_COUNT` nodes.

## Software on each agent

- Python 3 venv at `~/pydantic-agent/.venv` with `pydantic-ai-slim[openai]`
- `~/pydantic-agent/bid_agent.py` — the agent (see below)
- `~/pydantic-agent/agent.env` — endpoint, model, API key (mode 600; never logged)
- `~/pydantic-agent/{profile,jobs,bids}.json` — this agent's profile, the job pool, its bids

In the weave directory: `pydantic_agents.ipynb` (run the agents + analysis), `architecture.py` (the diagram the notebook shows; `python3 architecture.py --agents 4 --out diagram.svg` renders it standalone) and `results/<slice>/round-*.json`.

## The agent (`tools/bid_agent.py`)

```python
class Bid(BaseModel):                     # the contract with the model
    score: float = Field(ge=0, le=100)
    explanation: str = ""

provider = OpenAIProvider(base_url=LLM_BASE_URL, api_key=LLM_API_KEY)   # FABRIC gateway
agent = Agent(OpenAIChatModel(LLM_MODEL, provider=provider),
              output_type=Bid, system_prompt=SYSTEM_PROMPT, retries=2)

result = agent.run_sync(f"JOB:{job_json}\nAGENT:{profile_json}")
bid = result.output                        # a validated Bid, never hand-parsed JSON
```

- **Structured output** — PydanticAI constrains the reply to the `Bid` schema and
  re-asks (up to `retries`) if it does not validate. Set `LLM_NATIVE_OUTPUT=1` to use the
  server's JSON-schema mode instead of tool calls (better for small local models).
- **Provider-agnostic** — any OpenAI-compatible `/v1` endpoint: the FABRIC gateway,
  vLLM, Ollama, LiteLLM. Change `LLM_BASE_URL`, nothing else.
- **Independent scoring** — the prompt contains one job and this agent's profile only.
- **Fallback** — on any exception the agent scores the job with a weighted-utilisation
  cost model (feasibility → headroom → DTN locality → load → long-job penalty) and marks
  the bid `source: "fallback"`. SWARM logs the same event as `LLM_COST_FALLBACK`.

## Lifecycle (`pydantic_agents.py`, driven by `weave.sh`)

| Step | What happens |
|------|--------------|
| pre | Refuse a same-named slice — unless `REUSE_EXISTING` is on, in which case it is **adopted** (must contain `agent-N` nodes), Steps 1-2 are skipped, and the slice is **never deleted automatically** — not on failure, not on Stop; only by an explicit `stop` / `pa.stop()` |
| 1/4 | `new_slice`, `AGENT_COUNT` × (`add_node` + `add_fabnet()` — NIC_Basic joined to the site's FABNetv4 service in mode `auto`, with the `10.128.0.0/10` route) |
| 2/4 | blocking `submit()` (post-boot config puts the FABNet address + route on the VM), `wait_ssh()`, **re-fetch** the slice; each VM is asked (`ip addr`, `ip route`) to confirm FABNet is configured — fails otherwise |
| 3/4 | In parallel on every node: upload `bid_agent.py`, `setup-agent.sh`, `agent.env` (mode 600); run setup (venv, `pydantic-ai-slim[openai]`, endpoint probe) |
| 4/4 | **Self-test**: one real structured bid from `agent-1` — proves venv → PydanticAI → gateway → `Bid`. READY. |
| monitor | Hard: slice `StableOK` + SSH on every node (exit 1 → teardown only if this run created the slice and `KEEP_SLICE` is off). Soft: `bid_agent.py --selftest` (warning only) |
| stop | `slice.delete()` — on Stop, `weave.sh` runs it only if **this run provisioned the slice** (marker `results/<slice>/.created-by-run` containing this run's `WEAVE_RUN_ID`) **and** `KEEP_SLICE` is off; otherwise the log says how to delete explicitly |
| round | *Not part of the weave run.* `pa.run_round(...)` from the notebook or `python3 pydantic_agents.py round [SLICE]`: every agent scores the job pool in parallel; each agent's previous `bids.json` is removed first and the new one is accepted only if the agent exited 0 and its bids cover exactly this round's job ids |

### Endpoint reachability

FABRIC VMs may lack an IPv4 default route to the public internet, while the gateway
host is also present on the FABNet dataplane. `setup-agent.sh` probes
`LLM_BASE_URL/models`; if the public path fails and `GATEWAY_FABNET_IP` is set, it maps
the hostname to that address in `/etc/hosts` (TLS/SNI stay valid), prints the VM's
dataplane addresses and its route to the gateway, and probes again. This only works if
the VM actually has a FABNetv4 address — which is why the lifecycle uses `add_fabnet()`
(mode `auto`) and refuses to continue without one. Leave `GATEWAY_FABNET_IP` empty to disable.

## Arguments

| Arg | Default | Notes |
|-----|---------|-------|
| `SLICE_NAME` | `pydantic-agents` | |
| `AGENT_COUNT` | 3 | 1–8 |
| `LLM_BASE_URL` | `https://ai.fabric-testbed.net/v1` | any OpenAI-compatible endpoint |
| `LLM_MODEL` | `gpt-oss-20b` | must honour structured output and answer in seconds — on the gateway, `nemotron-nano-30b` works but is ~9× slower; `minimax-m2.7` and `qwen3.5-122b` are too slow for a per-job loop |
| `LLM_API_KEY` | *(empty)* | falls back to `FABRIC_LLM_API_KEY`, then `OPENAI_API_KEY` |
| `LLM_TIMEOUT` *(env only)* | 30 | seconds per model call before the agent falls back |
| `GATEWAY_FABNET_IP` | `10.141.1.2` | FABNet address of the gateway host; empty disables the `/etc/hosts` fallback |
| `KEEP_SLICE` | **on** | Stop (and failures) leave the slice running for the notebook; delete later with `pa.stop()` in the notebook, `python3 pydantic_agents.py stop SLICE`, or a Run with KEEP_SLICE off + Stop |
| `REUSE_EXISTING` | off | adopt an existing `SLICE_NAME` (kept by a previous run): re-install agents, run a fresh round, no provisioning. An adopted slice is never deleted by Stop or failures |
| `MONITOR_INTERVAL` | 60 | seconds |

## Webinar walkthrough (FABRIC Tips & Tricks — *When the Scheduler Becomes a Swarm*)

| Webinar part | Where it shows up in this weave |
|---|---|
| Part 1 · every resource runs an autonomous agent, one global job pool | one VM = one agent; all agents receive the same `jobs.json` and score it independently |
| Part 3 · *What one bid is, precisely* — one ⟨job, agent⟩ pair → `score 0..100` as structured output; `cost = 100 − score` | `Bid` model + `agent.run_sync(...)` in `bid_agent.py`; the results footer prints the cost rule |
| Part 3 · *And if the call fails?* — fall back to the analytic cost model, never block, never drop the job | `analytic_bid()`; fallback bids are marked `*` and counted |
| Part 4 · FABRIC LLM gateway: one OpenAI-compatible endpoint for the whole fleet, "set the base URL and pick a model" | `LLM_BASE_URL` / `LLM_MODEL` args → `OpenAIProvider(base_url=...)`; the endpoint probe in `setup-agent.sh` |
| Part 4 · model selection: honours structured output **and** answers fast | mean reasoning time in the results footer; try `LLM_MODEL=nemotron-nano-30b` and watch it |
| Part 5 · a fallback bid takes ~0 s, an LLM bid ~2–6 s — the mechanism behind the fairness result | compare `reasoning_time` of `llm` vs `fallback` bids in `results/<slice>/round-*.json` |

Suggested live demo: click **Run** before Part 3 (provisioning takes 3–5 min); by the
time you reach *What one bid is*, the log is printing bids with explanations.

## The notebook (`pydantic_agents.ipynb`)

Open it from the weave directory in LoomAI's JupyterLab once the weave says READY (Stop the weave or
leave it monitoring — either way the slice stays up with `KEEP_SLICE` on).

| Section | What it does |
|---|---|
| 0 · Connect | detects the slice (running weave → newest `results/` → your live slices that this weave built: only `agent-N` nodes **and** the `pydantic-agents` name prefix or a local `results/<slice>/`; nominees must be **live**, a `results/` folder never overrides a live slice), confirms liveness, lists the agents and their profiles, and draws an **architecture diagram** (inline SVG generated from the live slice: notebook → jobs → agents on FABNetv4 → gateway → bids) |
| 1 · Run rounds | `pa.run_rounds(SLICE, rounds=3, job_count=8)` — three rounds, each with a **different** job pool (seed, seed+1, …; `vary_jobs=False` repeats the same pool with a per-round `round_nonce` so the gateway cache is not measured); the bid matrix + winners print per round, each saved to `results/<slice>/round-<ts>-s<seed>.json` (~25 s per round) |
| 2 · Analyse all rounds | 2a mean bid by job type × agent · 2b **win rate** by job type × winning profile (stacked bars, %) · 2c LLM vs fallback per agent, seconds-per-LLM-bid box plot, mean seconds per round **per model** · 2d score spread per (type, agent) across rounds (labelled ≈ model variability only when the rounds used identical jobs, with the cache caveat spelled out) · 2e explanations of the latest round. `LAST_N` limits to the newest rounds |
| 3 · More rounds | `pa.run_rounds(..., rounds=2, seed=100, model='nemotron-nano-30b')` — another gateway model shows up as its own series in 2c; `jobs=[...]` for your own jobs |
| 4 · Tear down | `pa.stop(SLICE)` |

Typical webinar flow: **Run the weave before Part 3** (build takes 5–8 min) → when READY, show the
self-test bid in the Build Log → open the notebook → §0 diagram → §1 (three matrices appear over ~75 s)
→ §2 win-rate and timing plots → §3 two rounds with a slower model → §2c shows the model gap →
Stop the weave (slice stays) → delete from the notebook at the end.

## What to look at in the log

- Which profile wins which job type — `cpu_bound` → `cpu-heavy`, `ram_bound` → `memory-heavy`,
  `gpu` → `gpu`, `dtn` → `dtn-attached`. The model was never told this mapping; it reads the job.
- The explanations: one sentence per bid naming the deciding factor.
- Fallback count and mean reasoning time — the two numbers that matter when you put a
  model in a per-job loop (SWARM's webinar: a fallback bid takes ~0 s, an LLM bid ~2–6 s).

## Extending

- Point `LLM_BASE_URL` at a per-host Ollama (`http://127.0.0.1:11434/v1`, `LLM_NATIVE_OUTPUT=1`)
  to compare on-host inference with the gateway.
- Add peer context (other agents' `load`) to the prompt, as SWARM does for load-aware bids.
- Replace the synthetic pool with real jobs (e.g. Pegasus profiles) — `jobs.json` is just a list.
- Deploy the full system: see the SwarmAgents repository (`run_test.py --agent-type llm`).
