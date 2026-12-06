import collections, glob, json, re
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import statistics

FS = sorted(glob.glob('results/pydantic-agents/round-*.json'))[-24:]
R = json.load(open('results/pydantic-agents/rtt_matrix.json'))
CONDS = ["blind", "k=0.25", "k=0.5", "k=1.0"]
COL = {"blind": "#4a4a4a", "k=0.25": "#8fb8de", "k=0.5": "#4a7fb5", "k=1.0": "#1f4e79"}

def cond_of(d):
    pens = set()
    for a in d["agents"].values():
        for b in a["bids"]:
            m = re.search(r"rtt (\d+)ms -(\d+)", b["explanation"])
            if m: pens.add((int(m.group(1)), int(m.group(2))))
    if not pens or max(p for _, p in pens) == 0: return "blind"
    return {4: "k=0.25", 8: "k=0.5", 16: "k=1.0"}.get([p for r, p in pens if r == 16][0])

G = collections.defaultdict(list)
for f in FS:
    d = json.load(open(f))
    home = {j["id"]: j.get("data_home") for j in d["jobs"]}
    rtts, cross, wins = [], 0, []
    for jid, w in d["winners"].items():
        h = home.get(jid)
        v = R.get(f"{h}|{w}", 0.0)
        rtts.append(max(v, 0.0)); cross += int(w != h)
        for b in d["agents"].get(w, {}).get("bids", []):
            if b["job_id"] == jid: wins.append(b["score"]); break
    G[cond_of(d)].append((rtts, cross / len(rtts), statistics.mean(wins)))

plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})

fig, ax = plt.subplots(figsize=(5.2, 3.4))
means = [statistics.mean(statistics.mean(r) for r, _, _ in G[c]) for c in CONDS]
errs = [statistics.stdev([statistics.mean(r) for r, _, _ in G[c]]) / len(G[c]) ** .5 for c in CONDS]
ax.bar(CONDS, means, yerr=errs, capsize=4, color=[COL[c] for c in CONDS], width=.62)
for i, c in enumerate(CONDS):
    xs = [i + (j - 2.5) * .07 for j in range(len(G[c]))]
    ax.scatter(xs, [statistics.mean(r) for r, _, _ in G[c]], s=14, color="white", edgecolor="black", lw=.6, zorder=3)
ax.set_ylabel("mean assigned RTT (ms)"); ax.set_xlabel("latency penalty K")
ax.set_title("Assigned RTT by penalty strength"); ax.set_ylim(0, 45)
fig.tight_layout(); fig.savefig("fig1_rtt_by_cond.png", dpi=160); plt.close(fig)

fig, ax = plt.subplots(figsize=(5.2, 3.2))
bins = range(0, 115, 8)
for c in CONDS:
    v = [x for r, _, _ in G[c] for x in r]
    ax.hist(v, bins=bins, histtype="step", lw=1.4, color=COL[c], label=c, density=True)
ax.set_xlabel("assigned RTT (ms)"); ax.set_ylabel("density")
ax.set_title("Distribution of assigned RTT"); ax.legend(frameon=False, fontsize=8)
fig.tight_layout(); fig.savefig("fig2_rtt_hist.png", dpi=160); plt.close(fig)

fig, ax = plt.subplots(figsize=(5.2, 3.4))
cr = [statistics.mean(c for _, c, _ in G[k]) for k in CONDS]
ax.bar(CONDS, cr, color=[COL[c] for c in CONDS], width=.62)
for i, c in enumerate(CONDS):
    xs = [i + (j - 2.5) * .07 for j in range(len(G[c]))]
    ax.scatter(xs, [c2 for _, c2, _ in G[c]], s=14, color="white", edgecolor="black", lw=.6, zorder=3)
ax.set_ylim(0, .8); ax.set_ylabel("cross-site assignment rate"); ax.set_xlabel("latency penalty K")
ax.set_title("Cross-site placement (n=6 seeds, dots = seeds)")
fig.tight_layout(); fig.savefig("fig3_cross.png", dpi=160); plt.close(fig)

fig, ax = plt.subplots(figsize=(4.6, 3.4))
for c in CONDS:
    x = statistics.mean(statistics.mean(r) for r, _, _ in G[c])
    y = statistics.mean(w for _, _, w in G[c])
    ax.scatter(x, y, s=70, color=COL[c], zorder=3)
    ax.annotate(c, (x, y), textcoords="offset points", xytext=(7, 5), fontsize=8)
ax.set_xlabel("mean assigned RTT (ms)"); ax.set_ylabel("mean winning score")
ax.set_title("Quality traded for latency")
fig.tight_layout(); fig.savefig("fig4_pareto.png", dpi=160); plt.close(fig)
print("wrote 4 figures")
