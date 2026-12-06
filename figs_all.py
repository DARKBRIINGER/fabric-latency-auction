import collections, glob, json, statistics
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

PL = ["pydantic-agents", "pydantic-agents-2", "pydantic-agents-3"]
LAB = {"pydantic-agents": "P1 EDUKY/MAX/AMST", "pydantic-agents-2": "P2 STAR/TOKY/ATLA",
       "pydantic-agents-3": "P3 CLEM/CLEM/ATLA"}
CONDS = ["blind", "k=0.25", "k=0.5", "k=1.0"]
COL = ["#4a4a4a", "#8fb8de", "#4a7fb5", "#1f4e79"]

def load(pl):
    R = json.load(open(f"results/{pl}/rtt_matrix.json"))
    G = collections.defaultdict(list)
    for i, f in enumerate(sorted(glob.glob(f"results/{pl}/round-*.json"))[-24:]):
        d = json.load(open(f))
        home = {j["id"]: j.get("data_home") for j in d["jobs"]}
        rtts, cross, wins = [], 0, []
        for jid, w in d["winners"].items():
            h = home.get(jid)
            rtts.append(max(R.get(f"{h}|{w}", 0.0), 0.0)); cross += int(w != h)
            for b in d["agents"].get(w, {}).get("bids", []):
                if b["job_id"] == jid: wins.append(b["score"]); break
        G[CONDS[i // 6]].append((statistics.mean(rtts), cross / len(rtts), statistics.mean(wins)))
    return G

D = {p: load(p) for p in PL}
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})

fig, ax = plt.subplots(figsize=(6.4, 3.6))
w = .2
for j, c in enumerate(CONDS[1:]):
    vals, errs = [], []
    for p in PL:
        b = statistics.mean(v for v, _, _ in D[p]["blind"])
        vs = [(b - v) / b * 100 for v, _, _ in D[p][c]]
        vals.append(statistics.mean(vs))
        errs.append(statistics.stdev(vs) / len(vs) ** .5)
    xs = [i + (j - 1.5) * w for i in range(len(PL))]
    ax.bar(xs, vals, w, yerr=errs, capsize=3, color=COL[j + 1], label=c)
ax.set_xticks(range(len(PL))); ax.set_xticklabels([LAB[p] for p in PL], fontsize=8)
ax.set_ylabel("RTT reduction vs blind (%)"); ax.axhline(0, color="black", lw=.8)
ax.set_title("Reduction by placement and penalty strength"); ax.legend(frameon=False, fontsize=8)
fig.tight_layout(); fig.savefig("fig5_by_placement.png", dpi=160); plt.close(fig)

fig, ax = plt.subplots(figsize=(5.2, 3.0))
for p, m in zip(PL, ["o", "s", "^"]):
    xs = [statistics.mean(v for v, _, _ in D[p]["blind"])]
    ys = [statistics.mean(v for _, _, v in D[p]["blind"])]
    ax.scatter(xs, ys, marker=m, color="#4a4a4a", s=45)
    for c, col in zip(CONDS[1:], COL[1:]):
        ax.plot([statistics.mean(v for v, _, _ in D[p]["blind"]), statistics.mean(v for v, _, _ in D[p][c])],
                [statistics.mean(v for _, _, v in D[p]["blind"]), statistics.mean(v for _, _, v in D[p][c])],
                color=col, lw=1.2, ls=":")
        ax.scatter(statistics.mean(v for v, _, _ in D[p][c]), statistics.mean(v for _, _, v in D[p][c]),
                   marker=m, color=col, s=45)
ax.set_xlabel("mean assigned RTT (ms)"); ax.set_ylabel("mean winning score")
ax.set_title("Quality traded for latency, by placement")
fig.tight_layout(); fig.savefig("fig6_pareto_all.png", dpi=160); plt.close(fig)

fig, axs = plt.subplots(1, 3, figsize=(9, 3.1))
fig.subplots_adjust(wspace=.45)
for ax, p in zip(axs, PL):
    R = json.load(open(f"results/{p}/rtt_matrix.json"))
    ns = ["agent-1", "agent-2", "agent-3"]
    M = [[R.get(f"{a}|{b}", 0.0) for b in ns] for a in ns]
    im = ax.imshow(M, cmap="Blues")
    ax.set_xticks(range(3)); ax.set_xticklabels(ns, fontsize=7, rotation=45)
    ax.set_yticks(range(3)); ax.set_yticklabels(ns, fontsize=7)
    for i in range(3):
        for j in range(3):
            ax.text(j, i, f"{M[i][j]:.0f}", ha="center", va="center", fontsize=7,
                    color="white" if M[i][j] > 60 else "black")
    ax.set_title(LAB[p], fontsize=8)
fig.colorbar(im, ax=axs, shrink=.8, label="RTT (ms)")
fig.savefig("fig7_matrices.png", dpi=160, bbox_inches="tight"); plt.close(fig)
print("wrote 3 figures")
