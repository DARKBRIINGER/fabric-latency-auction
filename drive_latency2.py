#!/usr/bin/env python3
"""Multi-seed latency experiment. Usage: python drive_latency2.py <slice> [jobs] [seeds]"""
import json, re, statistics, sys
import pydantic_agents as pa

SLICE = sys.argv[1]
JOBS = int(sys.argv[2]) if len(sys.argv) > 2 else 12
SEEDS = int(sys.argv[3]) if len(sys.argv) > 3 else 5

nodes = pa.agent_nodes(pa._fablib().get_slice(SLICE))
names = [n.get_name() for n in nodes]

def rtt_ms(a, b):
    out, _ = a.execute(f"ping -c 3 -W 2 {b.get_management_ip()}", quiet=True)
    m = re.search(r"rtt min/avg/max/mdev = [\d.]+/([\d.]+)/", out)
    return float(m.group(1)) if m else -1.0

R = {(a.get_name(), b.get_name()): rtt_ms(a, b)
     for a in nodes for b in nodes if a.get_name() != b.get_name()}
print("RTT:", {f"{k[0]}>{k[1]}": v for k, v in sorted(R.items())})

peers = json.dumps({n.get_name(): n.get_management_ip() for n in nodes})
for n in nodes:
    n.execute("mkdir -p ~/pydantic-agent && cat > ~/pydantic-agent/peers.json <<'EOF'\n" + peers + "\nEOF", quiet=True)

def score(d, jobs):
    home = {j["id"]: names[(i + 1) % len(names)] for i, j in enumerate(jobs)}
    rtts, cross = [], 0
    for jid, w in d["winners"].items():
        if w != home[jid]:
            cross += 1
            r = R.get((w, home[jid]), -1)
            if r >= 0: rtts.append(r)
        else:
            rtts.append(0.0)
    return (round(statistics.mean(rtts), 1) if rtts else -1,
            round(cross / max(1, len(jobs)), 3))

rows = []
for seed in range(1, SEEDS + 1):
    jobs = pa.make_jobs(JOBS, seed)
    for i, j in enumerate(jobs):
        j["data_home"] = names[(i + 1) % len(names)]
    b = score(pa.run_round(SLICE, jobs=jobs), jobs)
    for n in nodes:
        n.execute("echo LATENCY_AWARE=1 >> ~/pydantic-agent/agent.env", quiet=True)
    a = score(pa.run_round(SLICE, jobs=jobs), jobs)
    for n in nodes:
        n.execute("sed -i '/^LATENCY_AWARE=/d' ~/pydantic-agent/agent.env", quiet=True)
    rows.append({"seed": seed, "blind_rtt": b[0], "aware_rtt": a[0],
                 "blind_cross": b[1], "aware_cross": a[1]})
    print(f"seed {seed}: blind={b} aware={a}", flush=True)

for k in ("rtt", "cross"):
    bl = [r[f"blind_{k}"] for r in rows if r[f"blind_{k}"] >= 0]
    aw = [r[f"aware_{k}"] for r in rows if r[f"aware_{k}"] >= 0]
    print(f"\n{k}: blind mean={statistics.mean(bl):.1f} sd={statistics.pstdev(bl):.1f} | "
          f"aware mean={statistics.mean(aw):.1f} sd={statistics.pstdev(aw):.1f} | "
          f"delta={statistics.mean(aw)-statistics.mean(bl):+.1f}")

open("latency_multiseed.json", "w").write(json.dumps(rows, indent=2))
print("\nwrote latency_multiseed.json")
