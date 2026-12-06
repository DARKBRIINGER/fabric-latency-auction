#!/usr/bin/env python3
"""
PydanticAI Scheduling Agents — FABlib lifecycle for the weave.

What this weave does
--------------------
It BUILDS the agent slice: AGENT_COUNT small VMs on FABRIC, each connected to FABNetv4,
each turned into one autonomous scheduling agent built with PydanticAI
(tools/bid_agent.py) and pointed at the FABRIC LLM gateway. It verifies FABNet on every
VM, installs the agent, checks the endpoint answers, and proves the path with one
self-test bid. Then it monitors the slice until you click Stop — and with KEEP_SLICE on,
Stop leaves the slice running for the notebook.

RUNNING the agents — bidding rounds, the bid matrix, analysis, model comparisons — lives
in pydantic_agents.ipynb (or `pydantic_agents.py round`). Every agent advertises a
different resource profile (like SWARM's agent_profiles.json), receives the SAME pool of
jobs, and asks the language model for a structured bid per job; the highest bid wins.
That is the decentralised scoring step of SWARM (https://swarm-workflows.org/) in
miniature: no scheduler process, every node bids on its own behalf.

FABlib concepts demonstrated
----------------------------
- Slice lifecycle: new_slice → add_node → add_fabnet (NIC + FABNetv4, mode auto) → submit →
  wait_ssh → get_slice (re-fetch!) → delete
- Per-node FABNetv4 (routable 10.128.0.0/10 dataplane addresses), verified on the VM
- Running software on nodes over SSH: node.upload_file / node.execute, in parallel
- Adopting an existing slice by name (REUSE_EXISTING) instead of re-provisioning

Usage (weave.sh calls these):
    python3 pydantic_agents.py start   SLICE_NAME
    python3 pydantic_agents.py monitor SLICE_NAME
    python3 pydantic_agents.py stop    SLICE_NAME
    python3 pydantic_agents.py round   [SLICE_NAME]    # one more bidding round (slice auto-detected if omitted)

From the notebook (pydantic_agents.ipynb):
    import pydantic_agents as pa
    summaries = pa.run_rounds("pydantic-agents", rounds=3, job_count=8)   # or run_round(...) for one

Configuration is read from the environment (weave.json args): AGENT_COUNT, LLM_BASE_URL, LLM_MODEL, LLM_API_KEY (or FABRIC_LLM_API_KEY / OPENAI_API_KEY),
GATEWAY_FABNET_IP, LLM_NATIVE_OUTPUT, LLM_TIMEOUT, KEEP_SLICE, REUSE_EXISTING.
"""
from __future__ import annotations

import json
import os
import random
import re
import sys
import tempfile
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional

SCRIPT_DIR = Path(__file__).resolve().parent
TOOLS_DIR = SCRIPT_DIR / "tools"
RESULTS_DIR = SCRIPT_DIR / "results"
REMOTE_HOME = "pydantic-agent"           # relative to the VM user's $HOME
RUN_ID = os.environ.get("WEAVE_RUN_ID") or f"local-{os.getpid()}"   # weave.sh sets it; notebook/CLI get a local id
IMAGE = "default_ubuntu_22"

# The four advertised hardware profiles, cycled over the agents. The VMs are identical;
# the *profile* is what each agent tells the model about itself — SWARM does the same with
# agent_profiles.json so a small testbed can stand in for a heterogeneous fleet.
PROFILES = [
    {"kind": "cpu-heavy",    "load": 0.25, "capacities": {"core": 32, "ram": 64,  "disk": 500,  "gpu": 0}, "dtns": []},
    {"kind": "memory-heavy", "load": 0.10, "capacities": {"core": 8,  "ram": 512, "disk": 1000, "gpu": 0}, "dtns": []},
    {"kind": "gpu",          "load": 0.40, "capacities": {"core": 16, "ram": 128, "disk": 500,  "gpu": 2}, "dtns": []},
    {"kind": "dtn-attached", "load": 0.15, "capacities": {"core": 8,  "ram": 32,  "disk": 2000, "gpu": 0},
     "dtns": [{"name": "dtn4", "ip": "192.168.100.4", "connectivity_score": 0.9}]},
]


# ----------------------------------------------------------------------------- config
def _flag(name: str, default: bool = False) -> bool:
    raw = os.environ.get(name)
    if raw is None or raw == "":
        return default
    return raw.strip().lower() in ("1", "true", "yes", "on")


def cfg() -> Dict[str, Any]:
    """Collect weave args from the environment, with the same defaults as weave.json."""
    api_key = (os.environ.get("LLM_API_KEY") or os.environ.get("FABRIC_LLM_API_KEY")
               or os.environ.get("OPENAI_API_KEY") or "")
    return {
        "agents": max(1, min(8, int(os.environ.get("AGENT_COUNT") or 3))),
        "jobs": max(1, min(40, int(os.environ.get("JOB_COUNT") or 8))),
        "base_url": (os.environ.get("LLM_BASE_URL") or "https://ai.fabric-testbed.net/v1").rstrip("/"),
        "model": os.environ.get("LLM_MODEL") or "gpt-oss-20b",
        "api_key": api_key,
        "gateway_fabnet_ip": os.environ.get("GATEWAY_FABNET_IP", "10.141.1.2").strip(),
        "native_output": os.environ.get("LLM_NATIVE_OUTPUT", "0"),
        "timeout": os.environ.get("LLM_TIMEOUT", "30"),
        "keep_slice": _flag("KEEP_SLICE", default=True),   # default ON: Stop / failure leave the slice up
        "reuse_existing": _flag("REUSE_EXISTING"),  # adopt a same-named slice instead of refusing
    }


def agent_names(n: int) -> List[str]:
    return [f"agent-{i}" for i in range(1, n + 1)]


def make_profiles(names: List[str]) -> Dict[str, Dict[str, Any]]:
    return {name: {"agent_id": name, **PROFILES[i % len(PROFILES)]} for i, name in enumerate(names)}


def make_jobs(count: int, seed: int = 42) -> List[Dict[str, Any]]:
    """A deterministic mixed job pool — each type 'wants' a different profile."""
    rng = random.Random(seed)
    kinds = ["cpu_bound", "ram_bound", "gpu", "dtn", "small"]
    jobs = []
    for i in range(1, count + 1):
        kind = kinds[(i - 1) % len(kinds)]
        job: Dict[str, Any] = {"id": f"job-{i:02d}", "type": kind, "data_in": [], "data_out": [],
                               "wall_time": rng.choice([5, 10, 20, 45, 90, 120])}
        if kind == "cpu_bound":
            job["capacities"] = {"core": rng.choice([16, 20, 24, 28]), "ram": rng.choice([8, 16, 32]), "disk": 20, "gpu": 0}
        elif kind == "ram_bound":
            job["capacities"] = {"core": rng.choice([2, 4]), "ram": rng.choice([200, 256, 384]), "disk": 50, "gpu": 0}
        elif kind == "gpu":
            job["capacities"] = {"core": rng.choice([4, 8]), "ram": rng.choice([32, 64]), "disk": 100, "gpu": 1}
        elif kind == "dtn":
            job["capacities"] = {"core": 2, "ram": 8, "disk": rng.choice([200, 500]), "gpu": 0}
            job["data_in"] = [{"name": "dtn4", "file": "/var/tmp/outgoing/file500M.txt"}]
            job["data_out"] = [{"name": "dtn4", "file": "/var/tmp/incoming/result.txt"}]
        else:
            job["capacities"] = {"core": rng.choice([1, 2]), "ram": rng.choice([2, 4]), "disk": 10, "gpu": 0}
        jobs.append(job)
    return jobs


# ------------------------------------------------------------------------- fablib utils
_FABLIB = {"mgr": None}


def _fablib():
    """One FablibManager per process (each new one re-validates the bastion key and prints about it)."""
    if _FABLIB["mgr"] is None:
        from fabrictestbed_extensions.fablib.fablib import FablibManager
        _FABLIB["mgr"] = FablibManager()
    return _FABLIB["mgr"]


def _retry(fn, *, attempts: int = 3, delay: float = 8.0, what: str = "ssh"):
    """Retry a FABlib SSH operation: bastion channel opens time out transiently on FABRIC."""
    last = None
    for i in range(attempts):
        try:
            return fn()
        except Exception as exc:          # paramiko/fablib raise plain Exceptions
            last = exc
            if i < attempts - 1:
                print(f"  {what}: {str(exc)[:90]} — retrying in {delay:.0f}s ({i + 2}/{attempts})", flush=True)
                time.sleep(delay)
    raise last


def get_fabnet_ip(node) -> str:
    """FABNetv4 address FABlib allocated to a node (only valid AFTER submit + re-fetch)."""
    try:
        iface = node.get_interface(network_name=f"FABNET_IPv4_{node.get_site()}")
        return str(iface.get_ip_addr()) if iface else "n/a"
    except Exception:
        return "n/a"


def parallel(nodes, fn, workers: int = 8) -> Dict[str, Any]:
    """Run fn(node) on every node concurrently; returns {node_name: result_or_exception}."""
    out: Dict[str, Any] = {}
    with ThreadPoolExecutor(max_workers=min(workers, max(1, len(nodes)))) as pool:
        futures = {pool.submit(fn, node): node.get_name() for node in nodes}
        for fut, name in futures.items():
            try:
                out[name] = fut.result()
            except Exception as exc:
                out[name] = exc
    return out


def agent_nodes(my_slice, names: Optional[List[str]] = None):
    """The slice's agent nodes, sorted by name (agent-1, agent-2, ...)."""
    nodes = [n for n in my_slice.get_nodes() if n.get_name().startswith("agent-")]
    if names:
        nodes = [n for n in nodes if n.get_name() in names]
    return sorted(nodes, key=lambda n: int(n.get_name().split("-")[-1]))


# ---------------------------------------------------------------------------- discovery
def _looks_like_ours(sl) -> bool:
    """Fingerprint of a slice this weave built: ONLY agent-N nodes, and either the default slice-name
    prefix or a local results/<slice>/ folder. SWARM deployments also name nodes agent-N, so node
    names alone are not enough."""
    names = [n.get_name() for n in sl.get_nodes()]
    if not names or not all(re.fullmatch(r"agent-\d+", n) for n in names):
        return False
    return sl.get_name().startswith("pydantic-agents") or (RESULTS_DIR / sl.get_name()).is_dir()


def find_agent_slices(fablib=None) -> List[Any]:
    """Live slices of this user that this weave built (see _looks_like_ours), newest lease first."""
    fablib = fablib or _fablib()
    found = []
    for sl in fablib.get_slices():
        try:
            if "StableOK" not in str(sl.get_state()):
                continue
            if _looks_like_ours(sl):
                found.append(sl)
        except Exception:
            continue
    def lease_start(sl):
        try:
            return str(sl.get_lease_start() or "")
        except Exception:
            return ""
    return sorted(found, key=lease_start, reverse=True)


def slice_is_live(slice_name: str, fablib=None) -> bool:
    """True if the slice exists and is StableOK. False on any error (missing slice, no credentials)."""
    try:
        return "StableOK" in str((fablib or _fablib()).get_slice(name=slice_name).get_state())
    except Exception:
        return False


def discover_slice(preferred: Optional[str] = None, fablib=None) -> tuple:
    """Work out which slice the notebook/CLI should talk to. Returns (slice_name, how).

    An explicit name or SLICE_NAME env var is taken as-is. Otherwise weave.json's active_run
    (written by LoomAI while a run is active) and the newest results/<slice>/ folders only
    *nominate* names — results/ outlives the slice it came from — and the answer must be one
    of your live slices with agent-N nodes. If none of the nominees is live, the newest live
    agent slice wins; a dead nominee is returned only when nothing is live (analysis only).
    Raises RuntimeError when nothing is found.
    """
    if preferred:
        return preferred, "given"
    if os.environ.get("SLICE_NAME"):
        return os.environ["SLICE_NAME"], "SLICE_NAME environment variable"

    nominees: List[tuple] = []
    try:
        active = json.loads((SCRIPT_DIR / "weave.json").read_text()).get("active_run") or {}
        name = (active.get("args") or {}).get("SLICE_NAME")
        if name:
            nominees.append((name, "weave.json active_run (the weave is running now)"))
    except Exception:
        pass
    for f in sorted(RESULTS_DIR.glob("*/round-*.json"), key=lambda f: f.stat().st_mtime, reverse=True):
        if f.parent.name not in [n for n, _ in nominees]:
            nominees.append((f.parent.name, f"results file {f.parent.name}/{f.name}"))

    try:
        live = [sl.get_name() for sl in find_agent_slices(fablib)]
        fabric_error = None
    except Exception as exc:
        live, fabric_error = [], exc

    if fabric_error is None:
        for name, how in nominees:
            if name in live:
                return name, how + ", confirmed live"
        if live:
            stale = f"; ignoring results from {', '.join(n for n, _ in nominees)} — no longer live" if nominees else ""
            how = ("your only live slice with agent-N nodes" if len(live) == 1
                   else f"newest of your live slices with agent-N nodes ({', '.join(live)})")
            return live[0], how + stale
        if nominees:
            return nominees[0][0], nominees[0][1] + " — NOT live any more: analysis only, rounds cannot run"
        raise RuntimeError("no slice found: no weave run is active, results/ is empty, and you have no live slice "
                           "with agent-N nodes — run the weave first (or pass the slice name explicitly)")
    # FABRIC could not be queried: best effort from the local nominees
    if nominees:
        return nominees[0][0], nominees[0][1] + f" (could not query FABRIC to confirm: {fabric_error})"
    raise RuntimeError(f"no slice found locally and FABRIC could not be queried: {fabric_error}")


# -------------------------------------------------------------------------------- start
_created_flag = {"value": False}


def _marker(slice_name: str) -> Path:
    """Ownership marker: contains the WEAVE_RUN_ID of the run that provisioned the slice.
    weave.sh deletes a slice on Stop / monitor failure only if the marker's id equals its own
    run id — an adopted slice never gets a marker, and a marker left by an earlier run of the
    same slice name carries a different id, so it can never authorise a delete."""
    return RESULTS_DIR / slice_name / ".created-by-run"


def _write_marker(slice_name: str) -> None:
    _marker(slice_name).parent.mkdir(parents=True, exist_ok=True)
    _marker(slice_name).write_text(RUN_ID + "\n")


def start(slice_name: str) -> None:
    c = cfg()
    if not c["api_key"]:
        print("ERROR: no LLM API key. Set the LLM_API_KEY arg, or export FABRIC_LLM_API_KEY / OPENAI_API_KEY.")
        print("       Create a FABRIC LLM gateway key in LoomAI Settings → AI, or via the FABRIC Credential Manager.")
        sys.exit(1)
    names = agent_names(c["agents"])
    print(f"This weave will: create {c['agents']} agent VM(s) on FABNetv4, install PydanticAI on each, "
          f"and verify one bid against {c['model']} at {c['base_url']}. Bidding rounds run from pydantic_agents.ipynb.")
    print(f"Options: KEEP_SLICE={'on' if c['keep_slice'] else 'off'} (Stop {'keeps' if c['keep_slice'] else 'deletes'} the slice), "
          f"REUSE_EXISTING={'on' if c['reuse_existing'] else 'off'}.")
    print("Typical time: 3-5 min provisioning + 1-2 min install.\n")

    fablib = _fablib()

    # A same-named slice: adopt it only when asked to; never delete a slice this run did not create.
    try:
        existing = fablib.get_slice(name=slice_name)
    except Exception:
        existing = None
    if existing is not None and not c["reuse_existing"]:
        print(f"ERROR: a slice named '{slice_name}' already exists (state {existing.get_state()}). "
              "Choose another SLICE_NAME, delete that slice yourself, or set REUSE_EXISTING to adopt it. "
              "Nothing was changed.")
        sys.exit(1)

    try:
        _provision_and_run(fablib, slice_name, names, c, existing)
    except BaseException as exc:      # includes SystemExit and KeyboardInterrupt (Stop button)
        if _created_flag["value"] and not c["keep_slice"]:
            print(f"### PROGRESS: Start failed — deleting the slice this run created ('{slice_name}')...")
            try:
                fablib.get_slice(name=slice_name).delete()
                _marker(slice_name).unlink(missing_ok=True)
                print("### PROGRESS: Slice deleted.")
            except Exception as del_exc:
                print(f"WARNING: could not delete '{slice_name}': {del_exc} — please delete it manually")
        elif _created_flag["value"]:
            print(f"### PROGRESS: Start failed — slice '{slice_name}' kept for debugging (KEEP_SLICE). "
                  f"Delete it with: python3 pydantic_agents.py stop {slice_name}")
        if isinstance(exc, SystemExit):
            raise
        print(f"ERROR: {exc or type(exc).__name__}")
        sys.exit(1)


def _provision_and_run(fablib, slice_name: str, names: List[str], c: Dict[str, Any], existing) -> None:
    """Steps 1-5. Raises on any failure; start() decides whether the slice must be deleted."""
    if existing is not None:
        # ---- Adopt: skip Steps 1-2, re-install (idempotent) and run a round ----------------
        print(f"### PROGRESS: Step 1-2/4 — Reusing existing slice '{slice_name}' (state {existing.get_state()}) — "
              "adopted, so Stop will leave it running; delete it explicitly when you are done")
        my_slice = existing
        nodes = agent_nodes(my_slice)
        have = [n.get_name() for n in nodes]
        if not have:
            raise RuntimeError(f"slice '{slice_name}' has no agent-N nodes — it was not created by this weave; "
                               "refusing to adopt it")
        if have != names:
            print(f"  note: slice has {len(have)} agent node(s) ({', '.join(have)}); AGENT_COUNT={len(names)} is ignored")
            names = have
    else:
        # ---- Step 1/5: describe the slice -------------------------------------------------
        print(f"### PROGRESS: Step 1/4 — Creating slice '{slice_name}' with {len(names)} agents...")
        my_slice = fablib.new_slice(name=slice_name)
        for name in names:
            # Small VMs: the "hardware" each agent advertises is a profile, not the VM.
            node = my_slice.add_node(name=name, cores=2, ram=8, disk=10, image=IMAGE)
            # FABNetv4 the easy way: add_fabnet() adds a NIC_Basic, joins it to the site's
            # FABNET_IPv4_<site> service, sets the interface to mode "auto" and adds the
            # 10.128.0.0/10 route via the FABNet gateway. The blocking submit() below then
            # configures the address and route on the VM (post_boot_config). Without the
            # "auto" mode the network is allocated but the VM never gets an address.
            node.add_fabnet(name="FABNET", net_type="IPv4", nic_type="NIC_Basic")

        # ---- Step 2/5: provision ------------------------------------------------------------
        print("### PROGRESS: Step 2/4 — Submitting slice to FABRIC (3-5 minutes)...")
        my_slice.submit()
        _created_flag["value"] = True     # from here on, a failure must tear down OUR slice (unless KEEP_SLICE)
        _write_marker(slice_name)         # lets weave.sh (same WEAVE_RUN_ID) know Stop may delete this slice
        print("### PROGRESS: Step 2/4 — Waiting for SSH on all nodes...")
        my_slice.wait_ssh(progress=True)
        my_slice = fablib.get_slice(name=slice_name)     # re-fetch: node objects go stale after submit
        nodes = agent_nodes(my_slice, names)

    verify_fabnet(nodes)
    install_agents(nodes, c)
    smoke_test(nodes[0], c)

    keeps = c["keep_slice"] or existing is not None
    why = "KEEP_SLICE" if c["keep_slice"] else "adopted slice"
    print(f"\n### PROGRESS: READY! {len(nodes)} PydanticAI agents are built and waiting for jobs.")
    print("  Next: open pydantic_agents.ipynb in this directory — it finds this slice, runs bidding rounds, "
          "and plots the results. CLI alternative:  python3 pydantic_agents.py round")
    print("  " + (f"Stop leaves the slice running ({why}); delete it later with  python3 pydantic_agents.py stop "
                  f"{slice_name}  or pa.stop() in the notebook." if keeps
                  else "Stop deletes the slice — turn KEEP_SLICE on if you want to keep using it from the notebook."))
    print("  Agents:")
    for node in nodes:
        print(f"    {node.get_ssh_command()}")


def smoke_test(node, c: Dict[str, Any]) -> None:
    """Step 4/4: one real bid from one agent — proves the whole path (venv → PydanticAI → gateway → Bid)."""
    print(f"### PROGRESS: Step 4/4 — Self-test: one structured bid from {node.get_name()} via {c['model']}...")
    stdout, _ = node.execute(f"cd ~/{REMOTE_HOME} && .venv/bin/python bid_agent.py --agent-id {node.get_name()} --selftest",
                             quiet=True)
    lines = stdout.strip().splitlines()
    probe = json.loads(lines[-1]) if lines else {}
    if not probe.get("ok"):
        raise RuntimeError(f"self-test bid failed on {node.get_name()}: {probe.get('error') or stdout[-300:]}")
    print(f"  Bid(score={probe['score']}, explanation=\"{probe['explanation']}\") in {probe['latency']}s")
    print("  In SWARM a bid becomes the scheduling cost the consensus round compares:  cost = 100 - score")


def verify_fabnet(nodes) -> None:
    """Confirm — on the VM, not in the slice model — that FABNetv4 is configured on every node."""
    def fabnet_status(node):
        allocated = get_fabnet_ip(node)
        if allocated == "n/a":
            return allocated, False
        stdout, _ = node.execute(f"ip -4 -o addr show | grep -c ' {allocated}/' ; "
                                 f"ip route show 10.128.0.0/10 | head -1", quiet=True)
        lines = stdout.strip().splitlines()
        has_addr = bool(lines) and lines[0].strip() != "0"
        has_route = len(lines) > 1 and "10.128.0.0/10" in lines[1]
        return allocated, has_addr and has_route
    status = parallel(nodes, fabnet_status)
    missing = []
    for node in nodes:
        res = status[node.get_name()]
        allocated, configured = (res if not isinstance(res, Exception) else ("n/a", False))
        if not configured:
            missing.append(node.get_name())
        print(f"  {node.get_name():<8} mgmt {node.get_management_ip():<40} fabnet {allocated}"
              f"{'' if configured else ' (NOT configured on the VM)'}  site {node.get_site()}")
    if missing:
        raise RuntimeError(f"FABNetv4 is not configured on the VM for {', '.join(missing)} (no address and/or no "
                           "10.128.0.0/10 route) — the dataplane path to the LLM gateway would not work")


def install_agents(nodes, c: Dict[str, Any]) -> None:
    """Step 3/5: upload bid_agent.py + setup script + env file to every node and run the setup (idempotent)."""
    print(f"### PROGRESS: Step 3/4 — Installing PydanticAI + checking the LLM endpoint on {len(nodes)} nodes (~1-2 min)...")
    with tempfile.NamedTemporaryFile("w", suffix=".env", delete=False) as env_file:
        env_file.write(f"LLM_BASE_URL={c['base_url']}\nLLM_MODEL={c['model']}\nLLM_API_KEY={c['api_key']}\n"
                       f"GATEWAY_FABNET_IP={c['gateway_fabnet_ip']}\nLLM_NATIVE_OUTPUT={c['native_output']}\n"
                       f"LLM_TIMEOUT={c['timeout']}\n")
        env_path = env_file.name
    try:
        def install(node):
            w = node.get_name()
            _retry(lambda: node.execute(f"mkdir -p ~/{REMOTE_HOME}", quiet=True), what=f"{w} ssh")
            for src, dst in ((TOOLS_DIR / "bid_agent.py", "bid_agent.py"), (TOOLS_DIR / "setup-agent.sh", "setup-agent.sh"),
                             (Path(env_path), "agent.env")):            # key travels over SSH, never via argv
                _retry(lambda: node.upload_file(str(src), f"{REMOTE_HOME}/{dst}"), what=f"{w} upload")
            stdout, stderr = _retry(lambda: node.execute(f"chmod 600 ~/{REMOTE_HOME}/agent.env && chmod +x ~/{REMOTE_HOME}/setup-agent.sh "
                                                         f"&& ~/{REMOTE_HOME}/setup-agent.sh", quiet=True), what=f"{w} ssh")
            if "Agent ready" not in stdout:
                raise RuntimeError(f"setup failed on {node.get_name()}:\n{stdout[-800:]}\n{stderr[-800:]}")
            return stdout
        results = parallel(nodes, install)
    finally:
        os.unlink(env_path)
    failed = {n: r for n, r in results.items() if isinstance(r, Exception)}
    for name, out in results.items():
        if not isinstance(out, Exception):
            tail = [l for l in out.splitlines() if "endpoint" in l or "pydantic-ai" in l]
            print(f"  {name}: " + " · ".join(l.strip() for l in tail))
    if failed:
        for name, exc in failed.items():
            print(f"ERROR: {exc}")
        raise RuntimeError(f"agent setup failed on {len(failed)} node(s): {', '.join(sorted(failed))}")


# -------------------------------------------------------------------------------- round
def run_round(slice_name: str, *, job_count: Optional[int] = None, jobs: Optional[List[Dict[str, Any]]] = None,
              model: Optional[str] = None, seed: int = 42, my_slice=None, nodes=None,
              c: Optional[Dict[str, Any]] = None, nonce: Optional[str] = None) -> Dict[str, Any]:
    """A bidding round: every agent scores every job in parallel; print the bid matrix; save results.

    Callable from the notebook or `pydantic_agents.py round SLICE`:
      jobs       — your own job list (same shape as make_jobs()); default: make_jobs(job_count, seed)
      model      — try another model for this round only (overrides the agent.env default on the VMs)
      nonce      — added to every job as "round_nonce" so a repeated job pool is still a distinct
                   payload: the gateway caches identical requests, and a cached answer would
                   measure the cache, not the model. Set automatically whenever jobs= is given.
    Returns the summary dict that is also written to results/<slice>/round-<timestamp>-s<seed>.json.
    """
    c = c or cfg()
    if my_slice is None:
        my_slice = _fablib().get_slice(name=slice_name)
    if nodes is None:
        nodes = agent_nodes(my_slice)
    if not nodes:
        raise RuntimeError(f"slice '{slice_name}' has no agent-N nodes")
    names = [n.get_name() for n in nodes]
    profiles = make_profiles(names)
    custom_pool = jobs is not None
    jobs = [dict(j) for j in (jobs or make_jobs(job_count or c["jobs"], seed))]
    if custom_pool and not nonce:
        # A caller-supplied pool is the same bytes every time it is used; without a nonce a second
        # run would be answered from the gateway cache instead of the model.
        nonce = uuid.uuid4().hex[:12]
    if nonce:
        for j in jobs:
            j["round_nonce"] = nonce
    model_used = model or c["model"]
    run_dir = RESULTS_DIR / slice_name
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "jobs.json").write_text(json.dumps(jobs, indent=2))
    for name, prof in profiles.items():
        (run_dir / f"{name}.profile.json").write_text(json.dumps(prof, indent=2))
    print(f"### PROGRESS: Bidding round — {len(nodes)} agents × {len(jobs)} jobs against {model_used}, "
          "all agents in parallel...")
    print("  profiles: " + ", ".join(f"{n}={profiles[n]['kind']}" for n in names))

    # Environment variables win over agent.env inside bid_agent.py, so a per-round model
    # override is just a prefix on the command — agent.env on the VM is left untouched.
    prefix = f"LLM_MODEL={model} " if model else ""

    def bid_round(node):
        name = node.get_name()
        _retry(lambda: node.upload_file(str(run_dir / "jobs.json"), f"{REMOTE_HOME}/jobs.json"), what=f"{name} upload")
        _retry(lambda: node.upload_file(str(run_dir / f"{name}.profile.json"), f"{REMOTE_HOME}/profile.json"), what=f"{name} upload")
        # Remove last round's file first and print it only if the agent exited 0 — otherwise a
        # crash would leave the previous round's bids.json in place and we would read stale bids.
        cmd = (f"cd ~/{REMOTE_HOME} && rm -f bids.json && {prefix}.venv/bin/python bid_agent.py --agent-id {name} "
               f"--profile profile.json --jobs jobs.json --out bids.json 2>bids.log && cat bids.json")
        stdout, _ = _retry(lambda: node.execute(cmd, quiet=True), what=f"{name} ssh")
        lines = stdout.strip().splitlines()
        if not lines:
            raise RuntimeError(f"{name}: bid_agent.py exited non-zero (see bids.log on the node)")
        result = json.loads(lines[-1])
        got = {b["job_id"] for b in result.get("bids", [])}
        want = {j["id"] for j in jobs}
        if got != want or result.get("agent_id") != name:
            raise RuntimeError(f"{name}: bids do not match this round (agent {result.get('agent_id')}, "
                               f"{len(got)} of {len(want)} jobs) — stale or partial output")
        return result
    t0 = time.time()
    results = parallel(nodes, bid_round)
    round_secs = time.time() - t0

    bad = {n: r for n, r in results.items() if isinstance(r, Exception)}
    for name, exc in bad.items():
        print(f"ERROR: no bids from {name}: {exc}")
        try:   # show the agent's own log so the cause is visible
            tail, _ = my_slice.get_node(name=name).execute(f"tail -n 8 ~/{REMOTE_HOME}/bids.log 2>/dev/null", quiet=True)
            for line in tail.strip().splitlines():
                print(f"    [{name}] {line}")
        except Exception:
            pass
    if bad:
        raise RuntimeError(f"bidding round failed on {len(bad)} of {len(names)} agent(s)")
    ok = {n: r for n, r in results.items() if not isinstance(r, Exception)}
    return summarize_round(slice_name, names, profiles, jobs, ok, round_secs, model_used, c["base_url"], seed=seed)


def run_rounds(slice_name: str, *, rounds: int = 3, job_count: int = 8, seed: int = 42,
               model: Optional[str] = None, jobs: Optional[List[Dict[str, Any]]] = None,
               vary_jobs: bool = True, **kw) -> List[Dict[str, Any]]:
    """Several bidding rounds back to back. With vary_jobs=True (default) each round gets a
    different job pool (seed, seed+1, ...) — more samples for win rates and timing. With
    vary_jobs=False — or a caller-supplied jobs= list, which cannot vary — every round repeats the
    SAME jobs plus a per-round "round_nonce" field, so the gateway cannot serve the previous
    round's cached answer. Returns the summaries (also saved)."""
    my_slice = kw.pop("my_slice", None) or _fablib().get_slice(name=slice_name)
    nodes = kw.pop("nodes", None) or agent_nodes(my_slice)
    out = []
    for i in range(rounds):
        print(f"\n===== Round {i + 1}/{rounds} =====")
        out.append(run_round(slice_name, my_slice=my_slice, nodes=nodes, job_count=job_count,
                             seed=seed + i if vary_jobs else seed, model=model, jobs=jobs,
                             nonce=None if (vary_jobs and jobs is None) else f"{i + 1}-{uuid.uuid4().hex[:12]}", **kw))
    t = [o["totals"] for o in out]
    print(f"\n{rounds} rounds done: {sum(x['llm'] for x in t)} LLM bids, {sum(x['fallback'] for x in t)} fallbacks, "
          f"mean reasoning time {sum(x['mean_reasoning_time'] for x in t) / rounds:.2f}s/bid")
    return out


def summarize_round(slice_name: str, names: List[str], profiles: Dict[str, Any], jobs: List[Dict[str, Any]],
                    results: Dict[str, Any], round_secs: float, model: str, endpoint: str,
                    seed: Optional[int] = None) -> Dict[str, Any]:
    """Print the bid matrix + winners, save results/<slice>/round-<ts>.json, return the summary."""
    print(f"### PROGRESS: Results (round took {round_secs:.0f}s)")
    scores = {(b["agent_id"], b["job_id"]): b for r in results.values() for b in r["bids"]}
    col = 14
    header = f"  {'job':<8}{'type':<10}" + "".join(f"{n:>{col}}" for n in names) + "   winner"
    print(header)
    print("  " + "-" * (len(header) - 2))
    winners: Dict[str, str] = {}
    for job in jobs:
        cells, best, best_score = [], "-", -1.0
        for n in names:
            b = scores.get((n, job["id"]))
            if b is None:
                cells.append(f"{'—':>{col}}")
                continue
            mark = "*" if b["source"] == "fallback" else ""
            cells.append(f"{b['score']:>{col - 1}.1f}{mark or ' '}")
            if b["score"] > best_score:
                best, best_score = n, b["score"]
        winners[job["id"]] = best
        print(f"  {job['id']:<8}{job['type']:<10}" + "".join(cells) + f"   {best} ({profiles.get(best, {}).get('kind', '')})")
    n_llm = sum(r["summary"]["llm"] for r in results.values())
    n_fb = sum(r["summary"]["fallback"] for r in results.values())
    mean_rt = (sum(b["reasoning_time"] for r in results.values() for b in r["bids"]) / max(1, n_llm + n_fb))
    print(f"\n  {n_llm} LLM bids, {n_fb} analytic fallbacks (*), mean reasoning time {mean_rt:.2f}s/bid, model {model}")
    if n_fb and n_llm == 0:
        first_err = next((b["error"] for r in results.values() for b in r["bids"] if b.get("error")), "")
        print(f"  WARNING: every bid fell back — the model was never reached. First error: {first_err or 'n/a'} "
              f"(check the model name / endpoint / key; per-agent details in ~/{REMOTE_HOME}/bids.log)")
    print("  In SWARM a bid becomes the scheduling cost the consensus round compares:  cost = 100 - score")
    print("  Sample explanations:")
    for job in jobs[:3]:
        b = scores.get((winners[job["id"]], job["id"]))
        if b:
            print(f"    {job['id']} → {b['agent_id']}: \"{b['explanation']}\"")
    summary = {"slice": slice_name, "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"), "model": model, "endpoint": endpoint,
               "seed": seed,
               "round_seconds": round(round_secs, 1), "profiles": profiles, "jobs": jobs, "agents": results,
               "winners": winners, "totals": {"llm": n_llm, "fallback": n_fb, "mean_reasoning_time": round(mean_rt, 3)}}
    run_dir = RESULTS_DIR / slice_name
    run_dir.mkdir(parents=True, exist_ok=True)
    # Unique per round: timestamp + seed, and a counter if two rounds land in the same second
    stem = f"round-{time.strftime('%Y%m%d-%H%M%S')}-s{seed if seed is not None else 'x'}"
    out_file = run_dir / f"{stem}.json"
    k = 1
    while out_file.exists():
        out_file = run_dir / f"{stem}-{k}.json"
        k += 1
    out_file.write_text(json.dumps(summary, indent=2))
    try:
        shown = out_file.relative_to(SCRIPT_DIR)
    except ValueError:
        shown = out_file
    print(f"  Full results saved to {shown}")
    summary["file"] = str(out_file)
    return summary


# --------------------------------------------------------------------------------- stop
def stop(slice_name: str) -> None:
    """Delete the slice. (weave.sh skips this on Stop when KEEP_SLICE is on.)"""
    fablib = _fablib()
    try:
        my_slice = fablib.get_slice(name=slice_name)
        print(f"### PROGRESS: Deleting slice '{slice_name}'...")
        my_slice.delete()
        _marker(slice_name).unlink(missing_ok=True)
        print(f"### PROGRESS: Slice '{slice_name}' deleted.")
    except Exception as exc:
        print(f"### PROGRESS: Slice not found or already deleted: {exc}")


# ------------------------------------------------------------------------------ monitor
def monitor(slice_name: str) -> None:
    """Hard checks (exit 1 → weave.sh stops): slice StableOK and every node answers SSH.
    Soft check (warning only): the LLM endpoint still returns a valid Bid from agent-1."""
    fablib = _fablib()
    try:
        my_slice = fablib.get_slice(name=slice_name)
        state = str(my_slice.get_state())
        if "StableOK" not in state:
            print(f"ERROR: slice state is {state} (expected StableOK)")
            sys.exit(1)
        nodes = agent_nodes(my_slice) or my_slice.get_nodes()
        for node in nodes:
            stdout, _ = node.execute("echo ok", quiet=True)
            if "ok" not in stdout:
                raise RuntimeError(f"{node.get_name()} did not answer")
    except SystemExit:
        raise
    except Exception as exc:
        print(f"ERROR: health check failed: {exc}")
        sys.exit(1)

    first = nodes[0]
    try:
        stdout, _ = first.execute(f"cd ~/{REMOTE_HOME} && .venv/bin/python bid_agent.py --agent-id {first.get_name()} --selftest",
                                  quiet=True)
        probe = json.loads(stdout.strip().splitlines()[-1])
        if probe.get("ok"):
            print(f"### PROGRESS: Healthy — {len(nodes)} nodes {state}; LLM bid from {first.get_name()} in {probe['latency']}s "
                  f"(score {probe['score']})")
        else:
            print(f"### PROGRESS: {len(nodes)} nodes {state}; WARNING — LLM endpoint check failed: {probe.get('error')} "
                  "(agents will fall back to the analytic cost model)")
    except Exception as exc:
        print(f"### PROGRESS: {len(nodes)} nodes {state}; WARNING — could not run LLM self-test: {exc}")


if __name__ == "__main__":
    actions = {"start": start, "stop": stop, "monitor": monitor, "round": lambda s: run_round(s)}
    if len(sys.argv) < 2 or sys.argv[1] not in actions or (len(sys.argv) < 3 and sys.argv[1] != "round"):
        print("Usage: pydantic_agents.py {start|stop|monitor} SLICE_NAME  |  pydantic_agents.py round [SLICE_NAME]")
        sys.exit(1)
    if sys.argv[1] == "round" and len(sys.argv) < 3:
        name, how = discover_slice()
        print(f"slice: {name}  ({how})")
        if not slice_is_live(name):
            print(f"ERROR: slice '{name}' is not live (or FABRIC cannot be reached) — cannot run a round")
            sys.exit(1)
        run_round(name)
    else:
        actions[sys.argv[1]](sys.argv[2])
