# Running the analysis on Kaggle

The notebook needs two data files and the `graph_analytics` package. It finds
both anywhere under `/kaggle/input/`, so the folder layout inside the dataset
does not matter.

## 1. Build the upload folder (on your machine)

```bash
python scripts/build_kaggle_dataset.py
# -> dist/kaggle_dataset/
#      data/merged_kpop_data.json
#      data/kpop_eval_2000_multihop_max3hop.json
#      src/graph_analytics/*.py
#      00_complete_analysis.ipynb
```

## 2. Create the Kaggle Dataset

1. kaggle.com → *Datasets* → *New Dataset* → drag the contents of
   `dist/kaggle_dataset/`. Keep it **private** until you decide to publish.
2. Licence: the data is derived from Vietnamese Wikipedia, so choose
   *CC BY-SA 4.0* and credit Wikipedia in the description.

(Command line alternative: `kaggle datasets init -p dist/kaggle_dataset`, edit
`dataset-metadata.json`, then `kaggle datasets create -p dist/kaggle_dataset`.)

## 3. Create the notebook

1. *Code* → *New Notebook* → *File* → *Import Notebook* → upload
   `notebooks/00_complete_analysis.ipynb`.
2. *Add Input* → select the dataset from step 2.
3. Settings: accelerator **None** (CPU), internet **off** is fine.
4. *Run All*. Expected runtime on a local 4-core CPU: about 1.5 minutes
   (set `QUICK_RUN=1` as an environment variable, or edit the first code cell,
   for a ~45 s smoke test). Kaggle CPU speed may differ.

Outputs (figures, metrics CSV/JSON, interactive HTML) are written to
`/kaggle/working/outputs/` and appear under the notebook's *Output* tab.

## Testing status

The Kaggle layout was simulated locally (dataset copied to
`/kaggle/input/<name>/`, notebook run from `/kaggle/working` with no
repository on the path): Run All finished without errors. The notebook has
**not** been run on kaggle.com yet. After you run it there, update the
testing table in the README.

## Optional: neural dense retrieval

The cell `RUN_NEURAL_DENSE` downloads
`paraphrase-multilingual-MiniLM-L12-v2` from Hugging Face. To use it, turn
internet on, `pip install sentence-transformers` if missing, and set the flag
to `True`. Report its numbers only after you have run it.
