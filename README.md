# Latency-Aware Bid Scoring in an LLM Auction Scheduler

Artifact for CSCI 5306 Milestone 3. An LLM auction scheduler in which each bid is penalized by the measured round-trip time between the job's data home and the bidding agent.

## Layout

- `tools/bid_agent.py` — bidding agent; measures RTT, renders it into the prompt, applies the penalty after the bid returns
- `drive_sweep.py` — experiment driver; builds the RTT matrix, runs conditions, scores each round
- `analyze_all.py` — stratified analysis across placements
- `figs_all.py`, `figs.py` — figure generation
- `results/pydantic-agents{,-2,-3}/` — round records and RTT matrices, one directory per placement
- `results/analysis_all.json` — analysis output
- `results/validation.json`, `latency.csv` — RTT validation against FABRIC OWL
- `paper.tex` — manuscript
- `fig*.png` — figures

## Conditions

`blind` (K=0) and K in {0.25, 0.5, 1.0}. Penalty is `min(40, rtt_ms * K)`, subtracted from the returned score, floored at zero.

## Placements

P1 EDUKY/MAX/AMST, P2 STAR/TOKY/ATLA, P3 CLEM/CLEM/ATLA. Six seeds x 15 jobs x 4 conditions per placement; 1,080 assignments, 3,240 bids, zero analytic fallbacks.

## Reproducing

Provision a three-node FABRIC slice with a layer-2 network, deploy `tools/bid_agent.py` to each node, then `python drive_sweep.py <slice> 15 6`. Analysis: `python analyze_all.py`, then `python figs_all.py`.

The LLM backend is OpenAI `gpt-4o-mini` reached over the public internet so that inference does not enter the measured RTT.
