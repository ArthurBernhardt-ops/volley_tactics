"""Generate movement, pass, attack, and combined-court diagnostics."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import matplotlib

HAS_DISPLAY = bool(os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"))
if not HAS_DISPLAY:
    matplotlib.use("Agg")

from volleyball_rl.rendering import generate_diagnostic_plots


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--show",
        action="store_true",
        help="display plots interactively when a graphical display is available",
    )
    parser.add_argument("--output-dir", default="outputs/debug")
    args = parser.parse_args()
    show = args.show and HAS_DISPLAY
    if args.show and not HAS_DISPLAY:
        print("No graphical display detected; saving plots without opening windows.")
    paths = generate_diagnostic_plots(args.output_dir, show=show)
    for name, path in paths.items():
        print(f"{name}: {path.resolve()}")


if __name__ == "__main__":
    main()
