"""Start the application: ``python -m autodnn [--folder PATH]``."""

import argparse
from pathlib import Path

if __name__ == "__main__":
    parser = argparse.ArgumentParser(prog="autodnn", description="Auto DNN Data Analyzer 2 (Updated)")
    parser.add_argument("--folder", type=Path, default=Path(__file__).resolve().parent.parent / "workspace",
                        help="where projects are kept (default: workspace/ beside the package)")
    from .gui import main
    main(parser.parse_args().folder)
