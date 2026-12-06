"""Stratified analysis across the three placements."""
import collections, glob, itertools, json, math, re, statistics

PLACES = ["pydantic-agents", "pydantic-agents-2", "pydantic-agents-3"]
CONDS = ["blind", "k=0.25", "k=0.5", "k=1.0"]
KS = {"k=0.25": 4, "k=0.5": 8, "k=1.0": 16}

def cond_of(d):
    pens = set()
    for a in d["agents"].values():
        for b in a["bids"]:
            m = re.search(r"rtt (\d+)ms -(\d+)", b["explanation"])
            if m:
                pens.add((int(m.group(1)), int(m.group(2))))
    if not pens or max(p for _, p in pens) == 0:
        return "blind"
    p16 = [p for r, p in pens if r == 16]
    if not p16:
        return "unknown"
    return {4: "k=0.25", 8: "k=0.5", 16: "k=1.0"}.get(p16[0], "unknown")

def metrics(d, R):
    home = {j["id"]: j.get("data_home") for j in d["jobs"]}
    jt = {j["id"]: j.get("type") for j in d["jobs"]}
    rtts, cross, wins = [], 0, []
    bt = collections.defaultdict(lambda: [0.0, 0, 0])
    for jid, w in d["winners"].items():
        h = home.get(jid)
        v = max(R.get(f"{h}|{w}", 0.0), 0.0)
        c = 1 if (h is not None and w != h) else 0
        rtts.append(v); cross += c
        t = jt.get(jid)
        bt[t][0] += v; bt[t][1] += c; bt[t][2] += 1
        for b in d["agents"].get(w, {}).get("bids", []):
            if b["job_id"] == jid:
                wins.append(b.get("score", 0.0)); break
    return dict(rtts=rtts, cross=cross, wins=wins, bytype=dict(bt))

def wilcoxon(x, y):
    diffs = [a - b for a, b in zip(x, y) if a - b != 0]
    n = len(diffs)
    if n == 0:
        return None
    order = sorted(range(n), key=lambda i: abs(diffs[i]))
    ranks = [0.0] * n
    i = 0
    while i < n:
        j = i
        while j + 1 < n and abs(diffs[order[j + 1]]) == abs(diffs[order[i]]):
            j += 1
        for t in range(i, j + 1):
            ranks[order[t]] = (i + j) / 2 + 1
        i = j + 1
    wpos = sum(ranks[i] for i in range(n) if diffs[i] > 0)
    mid = sum(ranks) / 2
    allw = [sum(ranks[i] for i in range(n) if s[i]) for s in itertools.product([0, 1], repeat=n)]
    p = sum(1 for s in allw if abs(s - mid) >= abs(wpos - mid) - 1e-9) / len(allw)
    return wpos, p

def two_prop(x1, n1, x2, n2):
    p1, p2 = x1 / n1, x2 / n2
    p = (x1 + x2) / (n1 + n2)
    se = math.sqrt(p * (1 - p) * (1 / n1 + 1 / n2)) or 1e-12
    z = (p1 - p2) / se
    return z, math.erfc(abs(z) / math.sqrt(2))

out = {}
pooled = collections.defaultdict(list)
for pl in PLACES:
    R = json.load(open(f"results/{pl}/rtt_matrix.json"))
    G = collections.defaultdict(list)
    files = sorted(glob.glob(f"results/{pl}/round-*.json"))[-24:]
    assert len(files) == 24, (pl, len(files))
    for i, f in enumerate(files):
        d = json.load(open(f))
        G[CONDS[i // 6]].append(metrics(d, R))
    print(f"\n=== {pl} (n={len(G['blind'])} seeds) ===")
    bm = statistics.mean(statistics.mean(r["rtts"]) for r in G["blind"])
    res = {}
    for c in CONDS:
        rs = G[c]
        allr = [v for r in rs for v in r["rtts"]]
        x = sum(r["cross"] for r in rs); n = len(allr)
        m = statistics.mean(allr)
        ch = (bm - m) / bm * 100
        print(f"  {c:7s} mean={m:6.2f} med={statistics.median(allr):6.2f} "
              f"cross={x/n:.3f} win={statistics.mean(w for r in rs for w in r['wins']):5.1f} "
              f"vs_blind={ch:+5.1f}%")
        res[c] = dict(mean_rtt=round(m, 3), median_rtt=statistics.median(allr),
                      cross_rate=round(x / n, 3), win=round(statistics.mean(w for r in rs for w in r['wins']), 2),
                      pct_vs_blind=round(ch, 1))
        pooled[c].append((pl, rs))
    for c in CONDS[1:]:
        w = wilcoxon([statistics.mean(r["rtts"]) for r in G["blind"]],
                     [statistics.mean(r["rtts"]) for r in G[c]])
        z, pz = two_prop(sum(r["cross"] for r in G["blind"]), sum(len(r["rtts"]) for r in G["blind"]),
                         sum(r["cross"] for r in G[c]), sum(len(r["rtts"]) for r in G[c]))
        print(f"  blind vs {c}: wilcoxon p={w[1]:.4f} | cross z={z:.2f} p={pz:.4f}")
        res[c]["wilcoxon_p"] = round(w[1], 4)
        res[c]["cross_z_p"] = round(pz, 4)
    out[pl] = res

print("\n=== pooled ===")
P = {}
for c in CONDS:
    means, rtts, cross, wins, n = [], [], 0, [], 0
    for pl, rs in pooled[c]:
        for r in rs:
            means.append(statistics.mean(r["rtts"]))
            rtts += r["rtts"]; cross += r["cross"]; n += len(r["rtts"])
            wins += r["wins"]
    P[c] = dict(means=means, rtts=rtts, cross=cross, n=n, wins=wins)
bm = statistics.mean(P["blind"]["means"])
for c in CONDS:
    p = P[c]
    print(f"  {c:7s} mean={statistics.mean(p['rtts']):6.2f} cross={p['cross']/p['n']:.3f} "
          f"win={statistics.mean(p['wins']):5.1f} vs_blind={(bm - statistics.mean(p['rtts']))/bm*100:+5.1f}%")
for c in CONDS[1:]:
    w = wilcoxon(P["blind"]["means"], P[c]["means"])
    z, pz = two_prop(P["blind"]["cross"], P["blind"]["n"], P[c]["cross"], P[c]["n"])
    print(f"  blind vs {c}: wilcoxon n={len(P['blind']['means'])} p={w[1]:.4f} | cross z={z:.2f} p={pz:.4f}")
    out.setdefault("pooled", {})[c] = dict(wilcoxon_p=round(w[1], 4), cross_z_p=round(pz, 4),
                                          pct_vs_blind=round((bm - statistics.mean(P[c]["rtts"])) / bm * 100, 1))
json.dump(out, open("results/analysis_all.json", "w"), indent=1)
print("\nwrote results/analysis_all.json")
