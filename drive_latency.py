#!/usr/bin/env python3
"""Latency-aware vs latency-blind driver. Usage: python drive_latency.py <slice> [jobs]"""
import json, re, statistics, sys
import pydantic_agents as pa

SLICE = sys.argv[1]
JOBS = int(sys.argv[2]) if len(sys.argv) > 2 else 9

nodes = pa.agent_nodes(pa._fablib().get_slice(SLICE))
names = [n.get_name() for n in nodes]
print("agents:", names)

def rtt_ms(a, b):
    out, _ = a.execute(f"ping -c 3 -W 2 {b.get_management_ip()}", quiet=True)
    m = re.search(r"rtt min/avg/max/mdev = [\d.]+/([\d.]+)/", out)
    return float(m.group(1)) if m else -1.0

R = {}
for a in nodes:
    for b in nodes:
        if a.get_name() == b.get_name(): continue
        R[(a.get_name(), b.get_name())] = rtt_ms(a, b)
print("RTT matrix:")
for k, v in sorted(R.items()): print("  ", k[0], "->", k[1], f"{v:.1f} ms")

peers = {n.get_name(): n.get_management_ip() for n in nodes}
payload = json.dumps(peers)
for n in nodes:
    n.execute("mkdir -p ~/pydantic-agent && cat > ~/pydantic-agent/peers.json <<'EOF'\n" + payload + "\nEOF", quiet=True)

jobs = pa.make_jobs(JOBS, 42)
for i, j in enumerate(jobs):
    j["data_home"] = names[(i + 1) % len(names)]

def metrics(tag, res):
    bids = res.get("bids", [])
    by_job = {}
    for b in bids: by_job.setdefault(b["job_id"], []).append(b)
    rtts, cross = [], 0
    for j in jobs:
        js = by_job.get(j["id"], [])
        if not js: continue
        w = max(js, key=lambda x: x["score"])
        if w["agent_id"] != j["data_home"]:
            cross += 1
            r = R.get((w["agent_id"], j["data_home"]), -1)
            if r >= 0: rtts.append(r)
        else:
            rtts.append(0.0)
    return {"arm": tag,
            "mean_assigned_rtt_ms": round(statistics.mean(rtts), 1) if rtts else -1,
            "cross_site_rate": round(cross / max(1, len(jobs)), 3)}

out = []
print("\n=== ARM A: latency-blind ===")
out.append(metrics("blind", pa.run_round(SLICE, jobs=jobs)))

for n in nodes:
    n.execute("echo LATENCY_AWARE=1 >> ~/pydantic-agent/agent.env", quiet=True)

print("\n=== ARM B: latency-aware ===")
out.append(metrics("aware", pa.run_round(SLICE, jobs=jobs)))

for n in nodes:
    n.execute("sed -i '/^LATENCY_AWARE=/d' ~/pydantic-agent/agent.env", quiet=True)

print("\n=== RESULT ===")
for r in out: print(r)
open("latency_result.json", "w").write(json.dumps({"rtt_matrix": {f"{k[0]}->{k[1]}": v for k, v in R.items()}, "arms": out}, indent=2))
