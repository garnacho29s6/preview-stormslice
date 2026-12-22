"""StormSlice-5G launcher (FastAPI + Uvicorn)."""
from __future__ import annotations

import argparse
import uvicorn


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run StormSlice-5G FastAPI Orchestrator & Tactical Console"
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--cert")
    parser.add_argument("--key")

    args = parser.parse_args()

    if bool(args.cert) != bool(args.key):
        parser.error("--cert and --key must be used together")

    scheme = "https" if args.cert else "http"
    print(f"StormSlice-5G Console: {scheme}://{args.host}:{args.port}")
    print(f"API Docs: {scheme}://{args.host}:{args.port}/docs")

    uvicorn.run(
        "app.main:app",
        host=args.host,
        port=args.port,
        log_level="warning",
        ssl_certfile=args.cert,
        ssl_keyfile=args.key,
    )


if __name__ == "__main__":
    main()