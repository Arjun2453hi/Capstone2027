#!/usr/bin/env bash
# Start the Margin web app and open it in the browser.
#
#   ./run.sh            Unit 3 deck on port 8003
#   ./run.sh 2          Unit 2 deck on port 8000
#   ./run.sh 3 --build  rebuild the frontend first
#
# Stop it with Ctrl+C.
set -e
cd "$(dirname "$0")"

UNIT="${1:-3}"
BUILD="no"
for arg in "$@"; do [ "$arg" = "--build" ] && BUILD="yes"; done

if [ "$UNIT" = "2" ]; then
  PORT=8000; ARGS=()
else
  PORT=8003; ARGS=(--dataset datasets/cc-unit3)
fi

if [ ! -x .venv/bin/python ]; then
  echo "No .venv found in $(pwd). Create it first: python3 -m venv .venv && .venv/bin/pip install -r requirements.txt"
  exit 1
fi

FRONT=05_agentic_editor/frontend
if [ "$BUILD" = "yes" ] || [ ! -d "$FRONT/dist" ]; then
  echo "Building the frontend..."
  (cd "$FRONT" && { [ -d node_modules ] || npm install; } && npm run build)
fi

# If the port is taken, try the next ones.
while lsof -iTCP:"$PORT" -sTCP:LISTEN >/dev/null 2>&1; do
  echo "Port $PORT is in use, trying $((PORT + 1))"
  PORT=$((PORT + 1))
done

URL="http://localhost:$PORT"
echo "Starting Unit $UNIT at $URL (Ctrl+C to stop)"
( sleep 3; open "$URL" 2>/dev/null || true ) &
exec .venv/bin/python 05_agentic_editor/serve.py --port "$PORT" "${ARGS[@]}"
