#!/usr/bin/env python3
"""
architecture.py — the "what we are about to do" diagram for the PydanticAI Agent Slice weave.

Generates an inline SVG from the real slice: notebook + job pool feed a bus → N agent VMs on
FABNetv4 (PydanticAI Agent, output_type = Bid, analytic fallback) → FABRIC LLM gateway → bids
back → bid matrix, winner = highest score, cost = 100 − score. Scales from 1 to 8 agents.

Used by pydantic_agents.ipynb (section 0):
    from architecture import architecture_svg
    SVG(architecture_svg(agent_names, profiles, model, endpoint))

Standalone (e.g. for slides):
    python3 architecture.py --agents 4 --out diagram.svg
    python3 architecture.py --agents 3 --model nemotron-nano-30b > diagram.svg
"""
from __future__ import annotations

import argparse
import sys
from typing import Any, Dict, List
from xml.sax.saxutils import escape as _xml


def _t(value: Any) -> str:
    """Escape a dynamic value for use as SVG text (model names, endpoints, agent names, profile kinds)."""
    return _xml(str(value))


def architecture_svg(agent_names, profiles, model, endpoint):
    """Inline SVG of what this notebook does — generated from the real slice (scales to 1-8 agents).
    All caller-supplied strings are XML-escaped before they are placed in the markup."""
    model, endpoint = _t(model), _t(endpoint)
    n = len(agent_names); W, H = 1000, 500; gap = 22
    aw = min(150, (880 - (n - 1) * gap) // n); f = min(1.0, aw / 150)           # shrink type for many agents
    total = n * aw + (n - 1) * gap; ax0 = 60 + (880 - total) // 2
    ay, ah = 160, 118; bus = 134
    ink, body, blue, green, red, hair, card = "#1C2433", "#46536A", "#0080B6", "#1F8A55", "#C24537", "#C9DCE6", "#F4F8FB"
    mono = 'font-family="Consolas, Menlo, monospace"'
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" font-family="Calibri, Helvetica, Arial, sans-serif">',
           f'<rect width="{W}" height="{H}" fill="white"/>',
           f'<text x="60" y="34" font-size="19" font-weight="700" fill="{ink}">One bidding round: every agent scores every job, the highest bid wins</text>',
           # notebook (left) and job pool (right) feed a horizontal "bus"
           f'<rect x="60" y="60" width="230" height="58" rx="6" fill="{card}" stroke="{hair}"/>',
           f'<text x="175" y="84" text-anchor="middle" font-size="14" font-weight="700" fill="{ink}">This notebook</text>',
           f'<text x="175" y="104" text-anchor="middle" font-size="12" fill="{body}">pa.run_rounds() · FABlib over SSH</text>',
           f'<rect x="710" y="60" width="230" height="58" rx="6" fill="{card}" stroke="{hair}"/>',
           f'<text x="825" y="84" text-anchor="middle" font-size="14" font-weight="700" fill="{ink}">Job pool · jobs.json</text>',
           f'<text x="825" y="104" text-anchor="middle" font-size="12" fill="{body}">cpu · ram · gpu · dtn · small — same for all</text>',
           f'<line x1="175" y1="118" x2="175" y2="{bus}" stroke="{body}" stroke-width="1.2"/>',
           f'<line x1="825" y1="118" x2="825" y2="{bus}" stroke="{body}" stroke-width="1.2"/>',
           f'<line x1="175" y1="{bus}" x2="825" y2="{bus}" stroke="{body}" stroke-width="1.2"/>',
           # slice frame with a vertical label on its left edge
           f'<rect x="{ax0 - 18}" y="{ay - 12}" width="{total + 36}" height="{ah + 30}" rx="8" fill="none" stroke="{hair}" stroke-dasharray="5 4"/>',
           f'<text transform="translate({ax0 - 25},{ay + ah / 2 + 3}) rotate(-90)" text-anchor="middle" font-size="9.5" fill="{body}" {mono}>slice · {n} VMs · FABNetv4</text>']
    for i, name in enumerate(agent_names):
        x = ax0 + i * (aw + gap); cx = x + aw / 2; kind = _t(profiles[name]["kind"]); name = _t(name)
        out += [f'<rect x="{x}" y="{ay}" width="{aw}" height="{ah}" rx="6" fill="white" stroke="{blue}" stroke-width="1.5"/>',
                f'<text x="{cx}" y="{ay + 22}" text-anchor="middle" font-size="{14 * f:.1f}" font-weight="700" fill="{ink}">{name}</text>',
                f'<text x="{cx}" y="{ay + 40}" text-anchor="middle" font-size="{11 * f:.1f}" fill="{blue}" {mono}>{kind}</text>',
                f'<text x="{cx}" y="{ay + 62}" text-anchor="middle" font-size="{11 * f:.1f}" fill="{body}">PydanticAI Agent</text>',
                f'<text x="{cx}" y="{ay + 78}" text-anchor="middle" font-size="{11 * f:.1f}" fill="{body}">output_type = Bid</text>',
                f'<text x="{cx}" y="{ay + 100}" text-anchor="middle" font-size="{10.5 * f:.1f}" fill="{red}">fallback: analytic cost</text>',
                # jobs down from the bus into the agent, bids up out of the agent
                f'<line x1="{cx - 10}" y1="{bus}" x2="{cx - 10}" y2="{ay - 3}" stroke="{body}" stroke-width="1.2" marker-end="url(#arr)"/>',
                f'<line x1="{cx + 10}" y1="{ay - 1}" x2="{cx + 10}" y2="{bus + 4}" stroke="{green}" stroke-width="1.2" marker-end="url(#arrg)"/>',
                # agent → gateway
                f'<line x1="{cx}" y1="{ay + ah}" x2="{cx}" y2="{ay + ah + 44}" stroke="{blue}" stroke-width="1.2" marker-end="url(#arrb)" marker-start="url(#dotb)"/>']
    gy = ay + ah + 46
    out += [f'<rect x="60" y="{gy}" width="880" height="56" rx="6" fill="#EAF6FB" stroke="{hair}"/>',
            f'<text x="500" y="{gy + 23}" text-anchor="middle" font-size="14" font-weight="700" fill="{ink}">FABRIC LLM gateway · {model} · one OpenAI-compatible endpoint for the whole fleet</text>',
            f'<text x="500" y="{gy + 43}" text-anchor="middle" font-size="11.5" fill="{body}" {mono}>{endpoint}</text>',
            f'<text x="60" y="{gy + 92}" font-size="12.5" fill="{ink}"><tspan font-weight="700">Down:</tspan> same jobs.json + this agent\'s profile → prompt "JOB:… AGENT:…" → one Bid(score 0-100, explanation) per job.</text>',
            f'<text x="60" y="{gy + 112}" font-size="12.5" fill="{ink}"><tspan font-weight="700" fill="{green}">Up:</tspan> bids.json from every agent → bid matrix → winner = highest score.  In SWARM the bid is the consensus cost: <tspan {mono}>cost = 100 − score</tspan></text>',
            f'<text x="60" y="{gy + 132}" font-size="12.5" fill="{ink}"><tspan font-weight="700" fill="{red}">Fallback:</tspan> if the model call fails, the agent bids from an analytic cost and marks the bid <tspan {mono}>fallback</tspan> (* in the matrix).</text>',
            '<defs>',
            f'<marker id="arr" markerWidth="8" markerHeight="8" refX="6" refY="4" orient="auto"><path d="M0,0 L8,4 L0,8 z" fill="{body}"/></marker>',
            f'<marker id="arrg" markerWidth="8" markerHeight="8" refX="6" refY="4" orient="auto"><path d="M0,0 L8,4 L0,8 z" fill="{green}"/></marker>',
            f'<marker id="arrb" markerWidth="8" markerHeight="8" refX="6" refY="4" orient="auto"><path d="M0,0 L8,4 L0,8 z" fill="{blue}"/></marker>',
            f'<marker id="dotb" markerWidth="6" markerHeight="6" refX="3" refY="3"><circle cx="3" cy="3" r="2.5" fill="{blue}"/></marker>',
            '</defs></svg>']
    return "\n".join(out)


def main() -> int:
    ap = argparse.ArgumentParser(description="Render the agent-slice architecture diagram as SVG")
    ap.add_argument("--agents", type=int, default=3, help="number of agents to draw (1-8)")
    ap.add_argument("--model", default=None, help="model name shown on the gateway box (default: weave config)")
    ap.add_argument("--endpoint", default=None, help="endpoint shown on the gateway box (default: weave config)")
    ap.add_argument("--out", default=None, help="write the SVG here (default: stdout)")
    args = ap.parse_args()
    import pydantic_agents as pa            # same directory: profiles + config defaults
    names = pa.agent_names(max(1, min(8, args.agents)))
    c = pa.cfg()
    svg = architecture_svg(names, pa.make_profiles(names), args.model or c["model"], args.endpoint or c["base_url"])
    if args.out:
        with open(args.out, "w") as f:
            f.write(svg)
        print(f"wrote {args.out}", file=sys.stderr)
    else:
        sys.stdout.write(svg)
    return 0


if __name__ == "__main__":
    sys.exit(main())
