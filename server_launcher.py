"""
Launch the FastAPI backend server for Road Detection.

Usage:
    python server_launcher.py [--port 8000] [--host 127.0.0.1]
"""
from __future__ import annotations

import argparse
import sys


def main() -> None:
    parser = argparse.ArgumentParser(description="Launch Road Detection backend server")
    parser.add_argument("--port", type=int, default=8000, help="Port to listen on")
    parser.add_argument("--host", type=str, default="127.0.0.1", help="Host to bind to")
    args = parser.parse_args()

    try:
        import uvicorn
    except ImportError:
        print("uvicorn not installed. Run: pip install uvicorn fastapi")
        sys.exit(1)

    print(f"Starting Road Detection backend on http://{args.host}:{args.port}")
    print("API docs: http://{}:{}/docs".format(args.host, args.port))
    print()

    uvicorn.run(
        "backend.app.main:app",
        host=args.host,
        port=args.port,
        reload=False,
        log_level="info",
    )


if __name__ == "__main__":
    main()
