"""Analysis for the latency-penalty sweep, placement 1."""
import collections, glob, itertools, json, math, re, statistics

FS = sorted(glob.glob('results/pydantic-agents/round-*.json'))[-24:]
R = json.load(open('results/pydantic-agents/rtt_matrix.json'))

def cond_of(d):
    pens = set()
    for a in d['agents'].values():
        for b in a['bids']:
            m = re.search(r'rtt (\d+)ms -(\d+)', b['explanation'])
            if m:
                pens.add((int(m.group(1)), int(m.group(2))))
    if not pens or max(p for _, p in pens) == 0:
        return 'blind'
    p16 = [p for r, p in pens if r == 16]
    return {4: 'k=0.25', 8: 'k=0.5', 16: 'k=1.0'}.get(p16[0], 'unknown')

def metrics(d):
    home = {j['id']: j.get('data_home') for j in d['jobs']}
    jt = {j['id']: j.get('type') for j in d['jobs']}
    rtts, cross, wins = [], 0, []
    bt = collections.defaultdict(lambda: [0.0, 0, 0])
    for jid, w in d['winners'].items():
        h = home.get(jid)
        v = R.get(f'{h}|{w}', -1.0)
        v = v if v >= 0 else 0.0
        c = 1 if (h is not None and w != h) else 0
        rtts.append(v); cross += c
        t = jt.get(jid)
        bt[t][0] += v; bt[t][1] += c; bt[t][2] += 1
        for b in d['agents'].get(w, {}).get('bids', []):
            if b['job_id'] == jid:
                wins.append(b.get('score', 0.0)); break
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

groups = collections.OrderedDict()
for f in FS:
    d = json.load(open(f))
    groups.setdefault(cond_of(d), []).append(metrics(d))

print(f"{'cond':8s} {'n':>3s} {'mean':>7s} {'med':>7s} {'iqr':>13s} {'cross':>7s} {'win':>6s}")
out = {}
for c, rs in groups.items():
    pooled = [v for r in rs for v in r['rtts']]
    q1, _, q3 = statistics.quantiles(pooled, n=4)
    x = sum(r['cross'] for r in rs); n = sum(len(r['rtts']) for r in rs)
    print(f"{c:8s} {len(rs):3d} {statistics.mean(pooled):7.1f} {statistics.median(pooled):7.1f} "
          f"{q1:5.1f}-{q3:5.1f} {x/n:7.3f} {statistics.mean(w for r in rs for w in r['wins']):6.1f}")
    out[c] = dict(seeds=len(rs), mean_rtt=round(statistics.mean(pooled), 2),
                  median_rtt=statistics.median(pooled), iqr=[q1, q3],
                  cross_rate=round(x / n, 3), cross=x, jobs=n,
                  win=round(statistics.mean(w for r in rs for w in r['wins']), 2),
                  bytype={k: dict(rtt=round(v[0] / v[2], 2), cross=v[1], n=v[2])
                          for k, v in collections.Counter().items()} if False else
                  {k: dict(rtt=round(v[0] / v[2], 2), cross=v[1], n=v[2])
                   for k, v in {kk: [sum(r['bytype'][kk][0] for r in rs if kk in r['bytype']),
                                     sum(r['bytype'][kk][1] for r in rs if kk in r['bytype']),
                                     sum(r['bytype'][kk][2] for r in rs if kk in r['bytype'])]
                                for kk in set().union(*[r['bytype'] for r in rs])}.items()})

base = groups['blind']
for c in list(groups)[1:]:
    x = groups[c]
    w = wilcoxon([statistics.mean(r['rtts']) for r in base],
                 [statistics.mean(r['rtts']) for r in x])
    z, pz = two_prop(sum(r['cross'] for r in base), sum(len(r['rtts']) for r in base),
                     sum(r['cross'] for r in x), sum(len(r['rtts']) for r in x))
    wc = wilcoxon([float(r["cross"]) for r in base], [float(r["cross"]) for r in x])
    print(f"blind vs {c}: wilcoxon W+={w[0]:.1f} p={w[1]:.4f} | cross z={z:.2f} p={pz:.4f}"
          f" | cross-count W+={wc[0]:.1f} p={wc[1]:.4f}")
    out[c]["cross_count"] = dict(W=wc[0], p=round(wc[1], 4))
    out[c]['wilcoxon'] = dict(W=w[0], p=round(w[1], 4))
    out[c]['cross_z'] = dict(z=round(z, 2), p=round(pz, 4))

json.dump(out, open('results/pydantic-agents/analysis.json', 'w'), indent=1)
print('wrote results/pydantic-agents/analysis.json')
