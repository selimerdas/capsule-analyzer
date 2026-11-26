"""Command-line interface.

Examples
--------
capsule-analyzer analyze photos/ -o results/
capsule-analyzer analyze photos/*.jpg -o results/ --px-per-mm 25.4
capsule-analyzer app            # open the browser interface
capsule-analyzer demo -o demo/  # synthetic example images
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from . import __version__


def _analyze(a):
    from .batch import find_images, run_study
    from .segment import SegParams
    images = find_images(a.inputs)
    if not images:
        print("No images found.", file=sys.stderr)
        return 1
    params = SegParams(threshold=a.threshold, min_diameter_mm=a.min_diameter,
                       max_diameter_mm=a.max_diameter, exclude_edge=not a.keep_edge)
    _, _, rep = run_study(images, a.output, px_per_mm=a.px_per_mm, params=params,
                          pattern=a.pattern, sf_threshold=a.sf_threshold,
                          save_overlays=not a.no_overlays)
    if rep:
        print("\n" + rep)
    print(f"\nResults written to {Path(a.output).resolve()}")
    return 0


def _app(a):
    try:
        from streamlit.web import cli as stcli
    except ImportError:
        print("The browser interface needs streamlit: pip install 'capsule-analyzer[app]'",
              file=sys.stderr)
        return 1
    app = Path(__file__).with_name("app.py")
    # skip Streamlit's first-run e-mail prompt (an empty credentials file)
    cred = Path.home() / ".streamlit" / "credentials.toml"
    if not cred.exists():
        try:
            cred.parent.mkdir(parents=True, exist_ok=True)
            cred.write_text('[general]\nemail = ""\n', encoding="utf-8")
        except OSError:
            pass
    sys.argv = ["streamlit", "run", str(app), "--server.headless", "false",
                "--browser.gatherUsageStats", "false"]
    return stcli.main()


def _demo(a):
    from .report import save_png
    from .synthetic import make_image
    out = Path(a.output)
    out.mkdir(parents=True, exist_ok=True)
    specs = [("F1", 4.0, 0.03), ("F2", 3.6, 0.06), ("F3", 4.4, 0.10)]
    k = 0
    for g, d, sf in specs:
        for b in (1, 2, 3):
            k += 1
            img, truth = make_image(n=45, d_mean_mm=d + 0.05 * (b - 2), sf_max=sf, seed=k)
            save_png(out / f"{g}_B{b}_photo1.png", img)
            truth.to_csv(out / f"{g}_B{b}_photo1_truth.csv", index=False)
    print(f"Synthetic demo images written to {out.resolve()}\n"
          f"Try: capsule-analyzer analyze {out} -o {out / 'results'}")
    return 0


def main(argv=None):
    p = argparse.ArgumentParser(prog="capsule-analyzer",
                                description="Size and sphericity of capsules/beads photographed on graph paper.")
    p.add_argument("--version", action="version", version=__version__)
    sub = p.add_subparsers(dest="cmd", required=True)

    a = sub.add_parser("analyze", help="analyse images or folders")
    a.add_argument("inputs", nargs="+", help="image files and/or folders")
    a.add_argument("-o", "--output", default="results", help="output folder")
    a.add_argument("--px-per-mm", type=float, default=None,
                   help="fixed scale; default: detect from graph paper")
    a.add_argument("--pattern", default=r"^(?P<group>[^_]+)_(?P<batch>[^_.]+)",
                   help="regex with named groups 'group' and 'batch' applied to file names "
                        "(default: GROUP_BATCH_anything.jpg)")
    a.add_argument("--sf-threshold", type=float, default=0.05)
    a.add_argument("--threshold", type=float, default=None,
                   help="manual colour threshold (default: automatic)")
    a.add_argument("--min-diameter", type=float, default=0.3, help="mm")
    a.add_argument("--max-diameter", type=float, default=None, help="mm")
    a.add_argument("--keep-edge", action="store_true", help="keep capsules cut by the image border")
    a.add_argument("--no-overlays", action="store_true")
    a.set_defaults(func=_analyze)

    s = sub.add_parser("app", help="open the browser interface")
    s.set_defaults(func=_app)

    d = sub.add_parser("demo", help="write synthetic example images")
    d.add_argument("-o", "--output", default="demo_images")
    d.set_defaults(func=_demo)

    args = p.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
