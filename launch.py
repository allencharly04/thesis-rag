"""Single-command launcher.

Usage:
    python launch.py            # starts the Streamlit UI
    python launch.py --index    # rebuilds the index first, then launches
    python launch.py --index-only
"""
import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).parent.resolve()


def run_indexer(rebuild: bool = False) -> None:
    cmd = [sys.executable, "-m", "ingest.indexer"]
    if rebuild:
        cmd.append("--rebuild")
    subprocess.run(cmd, cwd=ROOT, check=True)


def run_app() -> None:
    cmd = [
        sys.executable, "-m", "streamlit", "run",
        str(ROOT / "app" / "streamlit_app.py"),
        "--server.headless", "false",
    ]
    subprocess.run(cmd, cwd=ROOT, check=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--index", action="store_true",
                        help="Run the indexer before launching the UI")
    parser.add_argument("--rebuild", action="store_true",
                        help="With --index, drop and rebuild from scratch")
    parser.add_argument("--index-only", action="store_true",
                        help="Only run the indexer, don't launch the UI")
    args = parser.parse_args()

    if args.index or args.index_only:
        run_indexer(rebuild=args.rebuild)

    if not args.index_only:
        run_app()


if __name__ == "__main__":
    main()
