# Name That LLM

Code and notebooks for identifying the source of generated text using a hybrid TF-IDF, fine-tuned DeBERTa, and Random Forest classification pipeline.

## Project files

- `hybrid_tfidf_deberta_rf.py`: training, evaluation, checkpoint resuming, and prediction CLI.
- `NameThatLLM_trainingNotebook.ipynb`: Google Colab training workflow.
- `Data_exploration_TXD22_Data.ipynb`: dataset exploration and preprocessing.
- `requirements.txt`: dependencies used by the script and notebooks.

Datasets, trained model weights, the report, and the presentation are not included in this code repository. Training requires a dataset, and prediction requires trained model artifacts. The notebooks retain their original saved outputs.

## Setup

Create and activate a Python virtual environment, then install the dependencies:

```bash
python -m venv .venv
pip install -r requirements.txt
```

Activate `.venv` before running the install command (`.venv\Scripts\Activate.ps1` in Windows PowerShell, or `source .venv/bin/activate` on macOS/Linux). Dependency versions are not pinned to a verified training environment. Fine-tuning benefits from a compatible GPU and requires downloading the pretrained transformer model.

## Training

Place `TXD-22_utf8.csv` in the project directory. The original training workflow uses `Answer`, `Source`, and `Question` as the text, label, and prompt columns:

```bash
python hybrid_tfidf_deberta_rf.py train --data TXD-22_utf8.csv --text-col Answer --label-col Source --prompt-col Question --output-dir output --cv-folds 10 --keep-fold-models --chunk-long-texts --select-metric balanced_accuracy --epochs 6
```

For other datasets, adjust the file path and column names. Run `python hybrid_tfidf_deberta_rf.py train --help` for the available options.

## Prediction

Use an output directory containing the trained artifacts; for cross-validation, select a saved fold directory:

```bash
python hybrid_tfidf_deberta_rf.py predict --model-dir output/fold_01 --text "Text to classify"
```

## Notebooks

Open the notebooks in Jupyter or Google Colab. Update their original Google Drive paths and dataset filenames to match your environment before running them. Colab shell commands and magic commands require a notebook runtime.
