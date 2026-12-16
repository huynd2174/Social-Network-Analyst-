"""Build notebooks/00_complete_analysis.ipynb from the cell list below.

    python scripts/build_notebook.py            # write the notebook
    python scripts/build_notebook.py --execute  # write and run it (nbclient)

Keeping the notebook as code makes review and diffs easier than editing JSON.
"""

import argparse
import sys
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "notebooks" / "00_complete_analysis.ipynb"
sys.path.insert(0, str(ROOT / "scripts"))
from notebook_cells import CELLS  # noqa: E402


def build() -> nbf.NotebookNode:
    nb = nbf.v4.new_notebook()
    nb.metadata = {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python"},
    }
    for kind, src in CELLS:
        src = src.strip("\n")
        nb.cells.append(nbf.v4.new_markdown_cell(src) if kind == "md" else nbf.v4.new_code_cell(src))
    return nb


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--execute", action="store_true")
    ap.add_argument("--timeout", type=int, default=1800)
    ap.add_argument("--output", type=Path, default=OUT, help="where to write the notebook")
    args = ap.parse_args()
    nb = build()
    nbf.validate(nb)
    if args.execute:
        from nbclient import NotebookClient
        NotebookClient(nb, timeout=args.timeout, kernel_name="python3",
                       resources={"metadata": {"path": str(ROOT / "notebooks")}}).execute()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    nbf.write(nb, args.output)
    print(f"wrote {args.output} ({len(nb.cells)} cells, executed={args.execute})")


if __name__ == "__main__":
    main()
