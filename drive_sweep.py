#!/usr/bin/env python3
"""Penalty sweep. Usage: python drive_sweep.py <slice> [jobs] [seeds]"""
import ipaddress, json, re, statistics, sys
import pydantic_agents as pa

SLICE = sys.argv[1]
JOBS = int(sys.argv[2]) if len(sys.argv) > 2 else 12
SEEDS = int(sys.argv[3]) if len(sys.argv) > 3 else 3
CONDS = [("blind", None), ("k=0.25", 0.25), ("k=0.5", 0.5), ("k=1.0", 1.0)]

sl = pa._fablib().get_slice(SLICE)
nodes = pa.agent_nodes(sl)
names = [n.get_name() for n in nodes]
SUBNETS = []
for _nw in sl.get_networks():
    try:
        SUBNETS.append(_nw.get_subnet())
    except Exception:
        pass
DIP = {}
for _n in nodes:
    _out, _ = _n.execute("ip -4 -o addr show | awk '{print $4}'", quiet=True)
    for _cidr in _out.split():
        _a = ipaddress.ip_interface(_cidr).ip
        if any(_a in _s for _s in SUBNETS):
            DIP[_n.get_name()] = str(_a)
assert len(DIP) == len(nodes), DIP

def rtt_ms(a, b):
    out, _ = a.execute(f"ping -c 3 -W 2 {DIP[b.get_name()]}", quiet=True)
    m = re.search(r"rtt min/avg/max/mdev = [\d.]+/([\d.]+)/", out)
    return float(m.group(1)) if m else -1.0

R = {(a.get_name(), b.get_name()): rtt_ms(a, b)
     for a in nodes for b in nodes}
peers = json.dumps(DIP)
for n in nodes:
    n.execute("mkdir -p ~/pydantic-agent && cat > ~/pydantic-agent/peers.json <<'EOF'\n" + peers + "\nEOF", quiet=True)

def set_env(k):
    for n in nodes:
        n.execute("sed -i '/^LATENCY_AWARE=/d;/^LATENCY_K=/d' ~/pydantic-agent/agent.env", quiet=True)
        if k is not None:
            n.execute(f"echo LATENCY_AWARE=1 >> ~/pydantic-agent/agent.env; echo LATENCY_K={k} >> ~/pydantic-agent/agent.env", quiet=True)

def score(d, jobs):
    home = {j["id"]: j.get("data_home") for j in jobs if isinstance(j, dict)}
    rtts, cross, wins = [], 0, []
    for jid, w in d["winners"].items():
        h = home.get(jid)
        if h is not None and w != h:
            cross += 1
        bid = next((b for b in d["agents"].get(w, {}).get("bids", [])
                    if b["job_id"] == jid), None)
        if bid:
            wins.append(bid.get("score", 0.0))
            rtts.append(R.get((h, w), 0.0))
        else:
            rtts.append(R.get(w, 0.0) or 0.0)
    return (round(statistics.mean(rtts), 1) if rtts else -1,
            round(cross / max(1, len(d["winners"])), 3),
            round(statistics.mean(wins), 1) if wins else -1)

rows = []
for label, k in CONDS:
    set_env(k)
    for seed in range(1, SEEDS + 1):
        jobs = pa.make_jobs(JOBS, seed)
        for i, j in enumerate(jobs):
            j["data_home"] = names[(i + 1) % len(names)]
        r = score(pa.run_round(SLICE, jobs=jobs), jobs)
        rows.append({"cond": label, "seed": seed, "rtt": r[0], "cross": r[1], "win_score": r[2]})
        print(f"{label} seed{seed}: rtt={r[0]} cross={r[1]} win_score={r[2]}", flush=True)
set_env(None)

print("\n=== SWEEP ===")
print(f"{'cond':8s} {'rtt':>7s} {'cross':>7s} {'win_score':>10s}")
for label, _ in CONDS:
    sel = [r for r in rows if r["cond"] == label]
    print(f"{label:8s} {statistics.mean(r['rtt'] for r in sel):7.1f} "
          f"{statistics.mean(r['cross'] for r in sel):7.3f} "
          f"{statistics.mean(r['win_score'] for r in sel):10.1f}")
open("sweep_result.json", "w").write(json.dumps(rows, indent=2))
print("\nwrote sweep_result.json")
