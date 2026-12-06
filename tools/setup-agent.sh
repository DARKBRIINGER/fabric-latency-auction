#!/bin/bash
#
# setup-agent.sh — runs ON EACH AGENT VM (uploaded to ~/pydantic-agent/ by the weave).
#
#   1. Install a Python virtualenv with PydanticAI (+ the OpenAI-compatible client)
#   2. Load the agent's endpoint settings from ~/pydantic-agent/agent.env
#      (uploaded separately with mode 600 so the API key never appears in a log)
#   3. Verify the LLM endpoint is reachable — and if the public hostname is not,
#      map it to its FABNet address so inference traffic stays on the dataplane
#
# Idempotent: safe to re-run.
set -e
export DEBIAN_FRONTEND=noninteractive

AGENT_HOME="$HOME/pydantic-agent"
VENV="$AGENT_HOME/.venv"
ENV_FILE="$AGENT_HOME/agent.env"

echo "### PROGRESS: [$(hostname)] Installing Python + PydanticAI..."
sudo apt-get -qq update >/dev/null 2>&1 || true
sudo apt-get -qq install -y python3-venv python3-pip curl >/dev/null 2>&1
if [ ! -x "$VENV/bin/python" ]; then
  python3 -m venv "$VENV"
fi
"$VENV/bin/pip" install -q --upgrade pip
# pydantic-ai-slim[openai] = the Agent framework + the OpenAI wire-protocol client.
# Everything OpenAI-compatible (FABRIC gateway, vLLM, Ollama, LiteLLM) speaks this.
"$VENV/bin/pip" install -q "pydantic-ai-slim[openai]>=1.0"
echo "  $("$VENV/bin/python" -c 'import pydantic_ai, sys; print(f"pydantic-ai {pydantic_ai.__version__} on Python {sys.version.split()[0]}")')"

if [ ! -f "$ENV_FILE" ]; then
  echo "ERROR: $ENV_FILE missing — the weave uploads it before running this script" >&2
  exit 1
fi
chmod 600 "$ENV_FILE"
set -a; . "$ENV_FILE"; set +a
LLM_BASE_URL="${LLM_BASE_URL%/}"
HOST=$(echo "$LLM_BASE_URL" | sed -E 's#^https?://([^/:]+).*#\1#')

echo "### PROGRESS: [$(hostname)] Checking LLM endpoint $LLM_BASE_URL ..."
probe() {
  # curl prints 000 itself when the connection fails; guard only the empty case.
  local c
  c=$(curl -s -m 12 -o /dev/null -w '%{http_code}' \
        -H "Authorization: Bearer $LLM_API_KEY" "$LLM_BASE_URL/models" 2>/dev/null)
  echo "${c:-000}"
}
code=$(probe)
if [ "$code" = "000" ] && [ -n "$GATEWAY_FABNET_IP" ]; then
  # FABRIC VMs may have no IPv4 default route to the public internet, while the gateway
  # host is also present on the FABNet dataplane. Pin the hostname to that address so
  # TLS (SNI + certificate) still validates and inference traffic stays inside the testbed.
  echo "  $HOST not reachable over the public path — mapping it to $GATEWAY_FABNET_IP (FABNet)"
  grep -q " $HOST" /etc/hosts || echo "$GATEWAY_FABNET_IP $HOST" | sudo tee -a /etc/hosts >/dev/null
  # Show how this VM would reach the gateway, so a failure below is explainable from the log
  echo "  dataplane addresses: $(ip -4 -br addr | grep -v '^lo' | awk '{print $1"="$3}' | tr '\n' ' ')"
  echo "  route to gateway:    $(ip route get "$GATEWAY_FABNET_IP" 2>&1 | head -1)"
  code=$(probe)
fi
case "$code" in
  2[0-9][0-9]) echo "  endpoint OK (HTTP $code, key accepted)" ;;
  401|403)     echo "ERROR: endpoint reachable but the API key was rejected (HTTP $code)" >&2; exit 1 ;;
  000)         echo "ERROR: cannot reach $LLM_BASE_URL from this VM (no public IPv4 path, and the FABNet route above did not answer — verify the VM has a 10.128.0.0/10 address and that GATEWAY_FABNET_IP is current)" >&2; exit 1 ;;
  *)           echo "ERROR: $LLM_BASE_URL/models answered HTTP $code — check LLM_BASE_URL (it must be an OpenAI-compatible /v1 endpoint)" >&2; exit 1 ;;
esac

chmod +x "$AGENT_HOME/bid_agent.py"
echo "### PROGRESS: [$(hostname)] Agent ready — model $LLM_MODEL via $HOST"
