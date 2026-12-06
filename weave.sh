#!/bin/bash
#
# PydanticAI Scheduling Agents — Weave Orchestrator
#
# Entry point for the WebUI "Run" button. Thin shell around pydantic_agents.py:
#   start   - build the agent slice: AGENT_COUNT VMs, PydanticAI installed, one self-test bid
#   monitor - every MONITOR_INTERVAL s: slice healthy + LLM endpoint still answers
#   stop    - delete the slice (Stop button) — skipped when KEEP_SLICE is on
# Bidding rounds and analysis run from pydantic_agents.ipynb against the (kept) slice.
#
# All weave.json args arrive as environment variables and are read by the
# Python script (LLM_API_KEY is never echoed to this log).
#

SLICE_NAME="${SLICE_NAME:-${1:-pydantic-agents}}"
MONITOR_INTERVAL="${MONITOR_INTERVAL:-60}"
KEEP_SLICE="${KEEP_SLICE:-true}"      # default ON — Stop keeps the slice for the notebook
export KEEP_SLICE                     # pydantic_agents.py reads the same value
# Identifies THIS run. pydantic_agents.py writes it into the ownership marker when it provisions
# the slice, and cleanup below deletes the slice only if the marker carries this very id — a marker
# left behind by an earlier run of the same slice name can never authorise a delete.
WEAVE_RUN_ID="${WEAVE_RUN_ID:-$(date +%Y%m%d-%H%M%S)-$$}"
export WEAVE_RUN_ID

# Clean the name: only letters, numbers and hyphens
SLICE_NAME=$(echo "$SLICE_NAME" | sed 's/[^a-zA-Z0-9-]/-/g' | sed 's/--*/-/g' | sed 's/^-//;s/-$//')
if [ -z "$SLICE_NAME" ]; then
  echo "ERROR: SLICE_NAME not set" >&2
  exit 1
fi

SCRIPT="$(dirname "$0")/pydantic_agents.py"

keep_slice() { case "$(echo "$KEEP_SLICE" | tr 'A-Z' 'a-z')" in 1|true|yes|on) return 0 ;; *) return 1 ;; esac; }
# pydantic_agents.py writes WEAVE_RUN_ID into this file only after it has provisioned the slice
# itself. An adopted slice (REUSE_EXISTING) never gets it, and a stale marker from another run
# carries a different id — so Stop / failure only ever delete a slice THIS run created.
MARKER="$(dirname "$0")/results/$SLICE_NAME/.created-by-run"
may_delete() { ! keep_slice && [ -f "$MARKER" ] && [ "$(cat "$MARKER" 2>/dev/null)" = "$WEAVE_RUN_ID" ]; }

echo "PydanticAI Agent Slice — build"
echo "  slice:     $SLICE_NAME   run-id: $WEAVE_RUN_ID"
echo "  KEEP_SLICE=$KEEP_SLICE — Stop deletes the slice only if this run creates it and KEEP_SLICE is off"
echo "  agents:    ${AGENT_COUNT:-3}"
echo "  endpoint:  ${LLM_BASE_URL:-https://ai.fabric-testbed.net/v1}   model: ${LLM_MODEL:-gpt-oss-20b}"
echo "  Provisioning + install takes 5-8 minutes. Then open pydantic_agents.ipynb to run the agents."
echo ""

# --- Graceful shutdown (Stop button sends SIGTERM) ---
cleanup() {
  echo ""
  if may_delete; then
    echo "### PROGRESS: Stop requested — deleting slice..."
    python3 "$SCRIPT" stop "$SLICE_NAME" 2>&1 || true
  else
    if keep_slice; then reason="KEEP_SLICE is on"; else reason="this run adopted it rather than creating it"; fi
    echo "### PROGRESS: Stop requested — slice '$SLICE_NAME' is left running ($reason)."
    echo "  Delete it explicitly when you are done:  python3 $SCRIPT stop $SLICE_NAME   (or pa.stop() in analysis.ipynb)"
  fi
  echo "### PROGRESS: Done."
  exit 0
}
trap cleanup SIGTERM SIGINT

# --- Start ---
# start() cleans up after itself: it refuses to touch a pre-existing slice of the same
# name, and deletes the slice only if THIS run created it. So no stop here.
if ! python3 "$SCRIPT" start "$SLICE_NAME"; then
  echo "ERROR: Failed to start the agents"
  exit 1
fi

# --- Monitor loop ---
# "sleep N & wait $!" (not plain sleep) so SIGTERM is handled immediately.
echo "### PROGRESS: Monitoring every ${MONITOR_INTERVAL}s (click Stop to tear down)..."
while true; do
  if ! python3 "$SCRIPT" monitor "$SLICE_NAME"; then
    if may_delete; then
      echo "ERROR: Monitor detected a problem — cleaning up..."
      python3 "$SCRIPT" stop "$SLICE_NAME" 2>&1 || true
    else
      echo "ERROR: Monitor detected a problem — slice '$SLICE_NAME' left running (KEEP_SLICE on, or adopted slice)"
    fi
    exit 1
  fi
  sleep "$MONITOR_INTERVAL" &
  wait $! 2>/dev/null || true
done
