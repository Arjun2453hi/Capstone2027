"""Serve the React editor and local API. Build frontend/ first with npm run build."""
import argparse
import importlib
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

if __name__ == "__main__":
    import uvicorn

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--state-dir", type=Path, default=None, help="Optional separate local workspace state directory")
    parser.add_argument("--dataset", type=Path, default=None,
                        help="A deck run through the pipeline into its own folder, e.g. datasets/cc-unit3 (default: the unit 2 deck)")
    args = parser.parse_args()
    server = importlib.import_module("05_agentic_editor.src.web_api")
    dataset = server.load_dataset(args.dataset) if args.dataset else None
    uvicorn.run(server.create_app(state_dir=args.state_dir, dataset=dataset), host="127.0.0.1", port=args.port, log_level="info")
