"""Assemble the folder to upload as a Kaggle Dataset.

    python scripts/build_kaggle_dataset.py [--out dist/kaggle_dataset]

The folder holds the data files the notebook needs, the graph_analytics
package and the original modules it runs as the baseline. Nothing is uploaded; see docs/kaggle_guide.md.
"""

import argparse
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FILES = ["merged_kpop_data.json", "kpop_eval_2000_multihop_max3hop.json",
         # original 2025 inputs, used to run the original code as the baseline
         "korean_artists_graph_bfs.json", "kpop_ner_result.json", "kpop_relationships_result.json"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=ROOT / "dist" / "kaggle_dataset")
    args = ap.parse_args()
    out = args.out
    if out.exists():
        shutil.rmtree(out)
    (out / "data").mkdir(parents=True)
    for name in FILES:
        shutil.copy2(ROOT / "data" / name, out / "data" / name)
    for pkg in ("graph_analytics", "chatbot"):
        shutil.copytree(ROOT / "src" / pkg, out / "src" / pkg,
                        ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    for module in ("network_analysis_algorithms.py", "advanced_community_analysis.py",
                   "batch_shortest_path_runner.py", "run_benchmark.py"):
        shutil.copy2(ROOT / "src" / module, out / "src" / module)
    (out / "docs").mkdir()
    shutil.copy2(ROOT / "docs" / "batch_shortest_paths_results.md", out / "docs" / "batch_shortest_paths_results.md")
    shutil.copy2(ROOT / "notebooks" / "00_complete_analysis.ipynb", out / "00_complete_analysis.ipynb")
    size = sum(p.stat().st_size for p in out.rglob("*") if p.is_file()) / 1e6
    print(f"Wrote {out} ({size:.1f} MB). Upload it as a Kaggle Dataset.")


if __name__ == "__main__":
    main()
