#!/usr/bin/env python3
"""
Hybrid TF-IDF + fine-tuned DeBERTa + Random Forest framework (Algorithm 1)
==========================================================================

Evaluation protocols (choose with --cv-folds)
---------------------------------------------
* --cv-folds 0  (default): one prompt-aware, class-stratified 80:20 split (L : I = 8 : 2).
* --cv-folds 10          : prompt-aware, class-stratified 10-fold cross-validation. In each
                           iteration nine folds are used for training (+ validation) and one
                           for testing, so every sample is evaluated exactly once. All
                           responses derived from the same prompt are placed in the same fold.

Inside every iteration
----------------------
1. A validation set is carved out of the training portion (prompt-aware, --val-size).
2. DeBERTa is fine-tuned as a classifier on the TRAIN part only; after every epoch it is scored
   on VALIDATION, the best checkpoint is saved, and early stopping is applied.
3. Features:  T  = TF-IDF (unigrams + bigrams, 10,000-term vocabulary, fitted on train only)
              E,B= best fine-tuned DeBERTa checkpoint (tokens truncated to --max-length, 200)
              Phi= concatenation
4. Random Forest F (100 estimators) is trained on the train features.
5. Candidates (hybrid; optionally TF-IDF-only and DeBERTa-only) are scored on VALIDATION and
   on the TEST fold. Every candidate is evaluated on identical test partitions (paired design).
6. Q (best model) is the candidate with the best mean VALIDATION score across iterations.

Resuming
--------
Each finished iteration is saved to <output-dir>/fold_XX/fold_result.joblib immediately. If a run is
interrupted, re-run the SAME command: finished iterations (same settings and data) are loaded and
skipped; at most the iteration that was in progress is recomputed. Use --no-resume to start over.

Reported statistics
-------------------
Accuracy with a 95% CI (normal approximation to the binomial, p +/- 1.96*sqrt(p(1-p)/n),
n = number of evaluated test instances); two systems are significantly different at the 5%
level when their intervals do not overlap. Macro- and weighted-averaged precision / recall / F1
are reported side by side so class bias shows up as a divergence between the two.

Usage
-----
    python hybrid_tfidf_deberta_rf.py train --data dataset.csv --text-col essay \
        --label-col score --prompt-col prompt_id --cv-folds 10 --compare-baselines

    python hybrid_tfidf_deberta_rf.py predict --model-dir outputs --text "Some new text"

Install:
    pip install numpy pandas scipy scikit-learn joblib torch transformers sentencepiece protobuf tqdm
    (openpyxl is additionally needed for .xlsx, pyarrow for .parquet)
"""
from __future__ import annotations

import argparse
import contextlib
import gc
import hashlib
import html
import json
import logging
import math
import os
import random
import re
import shutil
import unicodedata
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import joblib
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
)
from sklearn.model_selection import KFold, StratifiedGroupKFold, StratifiedKFold, train_test_split
from sklearn.preprocessing import LabelEncoder

try:
    from tqdm.auto import tqdm
except ImportError:  # tqdm is optional
    def tqdm(x, **kwargs):
        return x

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("hybrid")
for _noisy in ("httpx", "httpcore", "huggingface_hub", "urllib3"):
    logging.getLogger(_noisy).setLevel(logging.WARNING)

METRIC_NAMES = ("accuracy", "balanced_accuracy",
                "precision_macro", "recall_macro", "f1_macro",
                "precision_weighted", "recall_weighted", "f1_weighted", "mcc")

TEXT_CANDIDATES = ["text", "essay", "full_text", "response", "content", "answer", "document"]
LABEL_CANDIDATES = ["label", "score", "target", "class", "y", "grade", "domain1_score"]
PROMPT_CANDIDATES = ["prompt", "prompt_id", "prompt_name", "prompt_text", "essay_set", "topic", "set"]

BEST_CKPT_DIRNAME = "deberta_best"
Z_95 = 1.96


# ============================================================================
# Configuration
# ============================================================================
@dataclass
class Config:
    # data
    data_path: str = ""
    text_col: Optional[str] = None
    label_col: Optional[str] = None
    prompt_col: Optional[str] = None      # "none" disables prompt-aware splitting
    output_dir: str = "outputs"
    # evaluation protocol
    cv_folds: int = 0                     # 0 = single holdout split; >=2 = prompt-aware k-fold CV
    test_size: float = 0.2                # holdout mode only: share of D used for testing (8:2)
    val_size: float = 0.1                 # share of the training portion used for validation
    seed: int = 42
    drop_duplicates: bool = True
    save_fold_models: bool = False        # CV mode: keep each fold's model + fine-tuned checkpoint
    resume: bool = True                   # skip iterations already finished in output_dir (same settings + data)
    # TF-IDF (T): unigrams + bigrams, 10k vocabulary
    tfidf_max_features: int = 10000
    tfidf_ngram_max: int = 2
    tfidf_min_df: int = 2
    # DeBERTa (E, B)
    model_name: str = "microsoft/deberta-v3-base"
    max_length: int = 200                 # fixed token budget of the contextual branch
    chunk_long_texts: bool = False        # True = average overlapping windows instead of truncating
    stride: int = 64                      # window overlap (only used if chunk_long_texts)
    batch_size: int = 16                  # feature-extraction batch size
    pooling: str = "mean"                 # "mean" or "cls"
    fp16: bool = True                     # mixed precision (CUDA only)
    # DeBERTa fine-tuning
    finetune: bool = True
    ft_epochs: int = 4
    ft_lr: float = 2e-5
    ft_batch_size: int = 16
    ft_grad_accum: int = 1
    ft_weight_decay: float = 0.01
    ft_warmup_ratio: float = 0.1
    ft_patience: int = 2                  # early stopping (epochs without validation improvement)
    ft_max_grad_norm: float = 1.0
    # Random Forest (F)
    n_estimators: int = 100
    class_weight: Optional[str] = None    # None or "balanced" (also applied to the fine-tuning loss)
    # model selection (on VALIDATION)
    compare_baselines: bool = False       # also evaluate TF-IDF-only and DeBERTa-only forests
    select_metric: str = "f1_macro"


# ============================================================================
# Utilities
# ============================================================================
def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def load_dataset(path: str) -> pd.DataFrame:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Dataset not found: {p}")
    ext = p.suffix.lower()
    if ext in {".csv", ".tsv", ".txt"}:
        last_err: Optional[Exception] = None
        for enc in ("utf-8", "utf-8-sig", "latin-1"):
            try:
                if ext == ".csv":
                    return pd.read_csv(p, encoding=enc)
                if ext == ".tsv":
                    return pd.read_csv(p, sep="\t", encoding=enc)
                return pd.read_csv(p, sep=None, engine="python", encoding=enc)
            except UnicodeDecodeError as e:
                last_err = e
        raise ValueError(f"Could not decode {p}: {last_err}")
    if ext in {".xlsx", ".xls"}:
        return pd.read_excel(p)
    if ext == ".json":
        return pd.read_json(p)
    if ext == ".jsonl":
        return pd.read_json(p, lines=True)
    if ext == ".parquet":
        return pd.read_parquet(p)
    raise ValueError(f"Unsupported file type: {ext}")


def _pick_column(df: pd.DataFrame, given: Optional[str], candidates: Sequence[str],
                 what: str, required: bool) -> Optional[str]:
    if given:
        if given not in df.columns:
            raise KeyError(f"{what} column '{given}' not found. Available: {list(df.columns)}")
        return given
    lower = {c.lower(): c for c in df.columns}
    for cand in candidates:
        if cand in lower:
            log.info("Auto-detected %s column: '%s'", what, lower[cand])
            return lower[cand]
    if required:
        raise KeyError(f"Could not auto-detect the {what} column. Pass --{what}-col. "
                       f"Available: {list(df.columns)}")
    return None


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """Accuracy, balanced accuracy, MCC, and macro- AND weighted-averaged precision/recall/F1."""
    out = {
        "accuracy": accuracy_score(y_true, y_pred),
        "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
        "mcc": matthews_corrcoef(y_true, y_pred),
    }
    for avg in ("macro", "weighted"):
        out[f"precision_{avg}"] = precision_score(y_true, y_pred, average=avg, zero_division=0)
        out[f"recall_{avg}"] = recall_score(y_true, y_pred, average=avg, zero_division=0)
        out[f"f1_{avg}"] = f1_score(y_true, y_pred, average=avg, zero_division=0)
    return {k: float(out[k]) for k in METRIC_NAMES}


def accuracy_ci(acc: float, n: int) -> Tuple[float, float]:
    """95% CI by the normal approximation to the binomial: p +/- 1.96 * sqrt(p(1-p)/n)."""
    half = Z_95 * math.sqrt(max(acc * (1.0 - acc), 0.0) / max(n, 1))
    return max(0.0, acc - half), min(1.0, acc + half)


def significance_table(results: Dict[str, dict]) -> pd.DataFrame:
    """Pairwise comparison of systems evaluated on identical test partitions.
    Two systems differ significantly at the 5% level when their 95% CIs do not overlap."""
    rows = []
    names = list(results)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            (la, ha), (lb, hb) = results[a]["accuracy_ci95"], results[b]["accuracy_ci95"]
            overlap = not (ha < lb or hb < la)
            rows.append({
                "system_a": a, "accuracy_a": results[a]["metrics"]["accuracy"],
                "ci95_a": f"[{la:.4f}, {ha:.4f}]",
                "system_b": b, "accuracy_b": results[b]["metrics"]["accuracy"],
                "ci95_b": f"[{lb:.4f}, {hb:.4f}]",
                "intervals_overlap": overlap,
                "significantly_different_5pct": not overlap,
            })
    return pd.DataFrame(rows)


# ============================================================================
# Step 1: preprocessing
# ============================================================================
_CTRL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_HTML_RE = re.compile(r"<[^>]+>")
_WS_RE = re.compile(r"\s+")


def clean_text(t) -> str:
    """Unicode-normalise, unescape HTML, strip tags/control chars, collapse whitespace.
    Case and punctuation are kept so DeBERTa sees natural text (TF-IDF lowercases itself)."""
    if not isinstance(t, str):
        t = "" if pd.isna(t) else str(t)
    t = unicodedata.normalize("NFKC", t)
    t = html.unescape(t)
    t = _HTML_RE.sub(" ", t)
    t = _CTRL_RE.sub(" ", t)
    return _WS_RE.sub(" ", t).strip()


def preprocess_dataset(df: pd.DataFrame, text_col: str, label_col: Optional[str],
                       prompt_col: Optional[str], drop_duplicates: bool) -> pd.DataFrame:
    """Returns a clean frame with columns: orig_index, text, [label], group."""
    out = pd.DataFrame({"orig_index": df.index.to_numpy(), "text": df[text_col].map(clean_text)})
    if label_col is not None:
        out["label"] = df[label_col].to_numpy()
    out["group"] = (pd.factorize(df[prompt_col].astype(str))[0] if prompt_col else -1)
    n0 = len(out)

    out = out[out["text"].str.len() > 0]
    if label_col is not None:
        out = out[out["label"].notna()]
    if drop_duplicates:
        subset = ["text", "label"] if label_col is not None else ["text"]
        out = out.drop_duplicates(subset=subset, keep="first")
    out = out.reset_index(drop=True)
    log.info("Preprocessing: %d -> %d rows (removed empty/unlabelled/duplicate)", n0, len(out))
    if len(out) == 0:
        raise ValueError("No usable rows remain after preprocessing.")
    return out


# ============================================================================
# Step 2: prompt-aware splits (holdout, validation carve-out, k-fold CV)
# ============================================================================
def prompt_aware_split(y: np.ndarray, groups: np.ndarray, frac: float, seed: int,
                       use_groups: bool, name: str = "test") -> Tuple[np.ndarray, np.ndarray]:
    """Returns (rest_idx, held_idx), where held_idx is ~`frac` of the data.
    Group-aware and class-stratified: every prompt lands entirely on one side.
    If there are fewer prompts than 1/frac, the held-out share becomes 1/n_prompts."""
    n = len(y)
    idx = np.arange(n)
    n_splits = max(2, int(round(1.0 / frac)))
    n_groups = len(np.unique(groups))

    if use_groups and n_groups >= 2:
        if n_groups < n_splits:
            log.warning("[%s split] only %d prompts for a %.0f%% share; holding out 1/%d of the "
                        "prompts instead.", name, n_groups, frac * 100, n_groups)
            n_splits = n_groups
        sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        rest_idx, held_idx = next(sgkf.split(np.zeros(n), y, groups))
        overlap = set(groups[rest_idx]) & set(groups[held_idx])
        assert not overlap, f"Prompt leakage in {name} split: {overlap}"
        return rest_idx, held_idx

    if use_groups:
        log.warning("[%s split] fewer than 2 prompt groups; using a stratified random split.", name)
    else:
        log.warning("[%s split] no prompt column supplied; using a stratified random split.", name)
    try:
        rest_idx, held_idx = train_test_split(idx, test_size=frac, random_state=seed, stratify=y)
    except ValueError:
        log.warning("[%s split] stratification impossible (rare classes); using a plain random split.", name)
        rest_idx, held_idx = train_test_split(idx, test_size=frac, random_state=seed)
    return rest_idx, held_idx


def make_cv_folds(y: np.ndarray, groups: np.ndarray, n_folds: int, seed: int,
                  use_groups: bool) -> List[Tuple[np.ndarray, np.ndarray]]:
    """Prompt-aware, class-stratified k-fold CV. Every sample lands in exactly one test fold,
    and all samples of a prompt share a fold."""
    n = len(y)
    n_groups = len(np.unique(groups))
    if use_groups and n_groups >= 2:
        if n_groups < n_folds:
            log.warning("Only %d prompts for %d folds; using %d folds (one or more prompts per fold).",
                        n_groups, n_folds, n_groups)
            n_folds = n_groups
        splitter = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=seed)
        folds = list(splitter.split(np.zeros(n), y, groups))
        for k, (tr, te) in enumerate(folds, 1):
            assert not (set(groups[tr]) & set(groups[te])), f"Prompt leakage in fold {k}"
    else:
        log.warning("No usable prompt grouping; falling back to stratified %d-fold CV.", n_folds)
        try:
            folds = list(StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
                         .split(np.zeros(n), y))
        except ValueError:
            log.warning("Stratification impossible (rare classes); using plain %d-fold CV.", n_folds)
            folds = list(KFold(n_splits=n_folds, shuffle=True, random_state=seed).split(np.zeros(n)))
    all_test = np.concatenate([te for _, te in folds])
    assert len(all_test) == n and len(np.unique(all_test)) == n, "Each sample must be tested exactly once"
    return [(np.asarray(tr), np.asarray(te)) for tr, te in folds]


# ============================================================================
# Fine-tuning DeBERTa on the training set, best checkpoint chosen on validation
# ============================================================================
def finetune_deberta(cfg: Config, train_texts: List[str], y_train: np.ndarray,
                     val_texts: List[str], y_val: np.ndarray,
                     class_names: List[str], out_dir: Path) -> Path:
    import torch
    from torch.utils.data import DataLoader
    from transformers import (AutoModelForSequenceClassification, AutoTokenizer,
                              get_linear_schedule_with_warmup)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_cuda = device.type == "cuda"
    use_amp = bool(cfg.fp16 and use_cuda)
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.get_device_capability()[0] >= 8) else torch.float16
    use_scaler = use_amp and amp_dtype == torch.float16
    if not use_cuda:
        log.warning("No GPU detected: fine-tuning on CPU will be very slow.")
    log.info("Fine-tuning %s on %s (amp=%s, dtype=%s)", cfg.model_name, device, use_amp,
             str(amp_dtype).split(".")[-1] if use_amp else "fp32")

    best_dir = out_dir / BEST_CKPT_DIRNAME
    shutil.rmtree(best_dir, ignore_errors=True)  # a recomputed fold never inherits stale checkpoints
    num_labels = len(class_names)
    tokenizer = AutoTokenizer.from_pretrained(cfg.model_name, use_fast=True)
    model = AutoModelForSequenceClassification.from_pretrained(
        cfg.model_name, num_labels=num_labels,
        id2label={i: c for i, c in enumerate(class_names)},
        label2id={c: i for i, c in enumerate(class_names)},
    ).float().to(device)  # fp32 master weights (newer transformers may load the fp16 checkpoint as fp16)

    def tok(texts):
        return tokenizer(texts, truncation=True, max_length=cfg.max_length)["input_ids"]

    train_ids, val_ids = tok(train_texts), tok(val_texts)

    def collate(batch):
        padded = tokenizer.pad({"input_ids": [b[0] for b in batch]}, padding=True, return_tensors="pt")
        labels = torch.tensor([b[1] for b in batch], dtype=torch.long)
        return padded["input_ids"], padded["attention_mask"], labels

    gen = torch.Generator()
    gen.manual_seed(cfg.seed)
    train_loader = DataLoader(list(zip(train_ids, y_train.tolist())), batch_size=cfg.ft_batch_size,
                              shuffle=True, collate_fn=collate, generator=gen)
    val_loader = DataLoader(list(zip(val_ids, y_val.tolist())), batch_size=cfg.ft_batch_size * 2,
                            shuffle=False, collate_fn=collate)

    weights = None
    if cfg.class_weight == "balanced":
        counts = np.bincount(y_train, minlength=num_labels).astype(np.float64)
        w = len(y_train) / (num_labels * np.maximum(counts, 1.0))
        weights = torch.tensor(w, dtype=torch.float32, device=device)
    loss_fn = torch.nn.CrossEntropyLoss(weight=weights)

    no_decay = ("bias", "LayerNorm.weight", "layernorm", "layer_norm")
    params = [
        {"params": [p for n, p in model.named_parameters() if not any(nd in n for nd in no_decay)],
         "weight_decay": cfg.ft_weight_decay},
        {"params": [p for n, p in model.named_parameters() if any(nd in n for nd in no_decay)],
         "weight_decay": 0.0},
    ]
    optimizer = torch.optim.AdamW(params, lr=cfg.ft_lr)
    updates_per_epoch = math.ceil(len(train_loader) / cfg.ft_grad_accum)
    total_updates = updates_per_epoch * cfg.ft_epochs
    scheduler = get_linear_schedule_with_warmup(optimizer, int(cfg.ft_warmup_ratio * total_updates),
                                                total_updates)
    try:
        scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)
    except (AttributeError, TypeError):  # older torch
        scaler = torch.cuda.amp.GradScaler(enabled=use_scaler)

    def amp_ctx():
        return torch.autocast(device_type="cuda", dtype=amp_dtype) if use_amp else contextlib.nullcontext()

    def evaluate_val() -> Tuple[Dict[str, float], float]:
        model.eval()
        preds, total_loss, n = [], 0.0, 0
        with torch.no_grad():
            for ids, mask, lab in val_loader:
                ids, mask, lab = ids.to(device), mask.to(device), lab.to(device)
                with amp_ctx():
                    logits = model(input_ids=ids, attention_mask=mask).logits
                total_loss += loss_fn(logits.float(), lab).item() * len(lab)
                n += len(lab)
                preds.append(logits.argmax(-1).cpu().numpy())
        return compute_metrics(y_val, np.concatenate(preds)), total_loss / max(n, 1)

    best_score, best_epoch, bad_epochs = -math.inf, 0, 0
    history: List[dict] = []
    for epoch in range(1, cfg.ft_epochs + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        running, seen = 0.0, 0
        for step, (ids, mask, lab) in enumerate(tqdm(train_loader, desc=f"Fine-tune epoch {epoch}/{cfg.ft_epochs}")):
            ids, mask, lab = ids.to(device), mask.to(device), lab.to(device)
            with amp_ctx():
                logits = model(input_ids=ids, attention_mask=mask).logits
            loss = loss_fn(logits.float(), lab)
            scaler.scale(loss / cfg.ft_grad_accum).backward()
            running += loss.item() * len(lab)
            seen += len(lab)
            if (step + 1) % cfg.ft_grad_accum == 0 or (step + 1) == len(train_loader):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.ft_max_grad_norm)
                scaler.step(optimizer)
                scaler.update()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)

        val_metrics, val_loss = evaluate_val()
        score = val_metrics[cfg.select_metric]
        history.append({"epoch": epoch, "train_loss": running / max(seen, 1), "val_loss": val_loss,
                        **{f"val_{k}": v for k, v in val_metrics.items()}})
        log.info("Epoch %d | train_loss %.4f | val_loss %.4f | val_%s %.4f",
                 epoch, running / max(seen, 1), val_loss, cfg.select_metric, score)

        if score > best_score:
            best_score, best_epoch, bad_epochs = score, epoch, 0
            best_dir.mkdir(parents=True, exist_ok=True)
            model.save_pretrained(best_dir)
            tokenizer.save_pretrained(best_dir)
            log.info("  new best checkpoint saved (epoch %d, val_%s %.4f)", epoch, cfg.select_metric, score)
        else:
            bad_epochs += 1
            if bad_epochs >= cfg.ft_patience:
                log.info("Early stopping: no validation improvement for %d epoch(s).", bad_epochs)
                break

    (out_dir / "finetune_history.json").write_text(json.dumps(
        {"best_epoch": best_epoch, f"best_val_{cfg.select_metric}": best_score, "history": history}, indent=2))
    log.info("Fine-tuning finished. Best epoch: %d (val_%s %.4f)", best_epoch, cfg.select_metric, best_score)

    del model, optimizer, scheduler, scaler
    gc.collect()
    if use_cuda:
        torch.cuda.empty_cache()
    return best_dir


# ============================================================================
# Statistical features T: TF-IDF (unigrams + bigrams, 10k vocabulary)
# ============================================================================
def build_tfidf(cfg: Config) -> TfidfVectorizer:
    """Unigrams = single words ("good"); bigrams = pairs of consecutive words ("not good").
    ngram_range=(1, 2) puts both in one vocabulary, capped at the 10,000 highest-frequency terms."""
    return TfidfVectorizer(
        lowercase=True,
        strip_accents="unicode",
        ngram_range=(1, cfg.tfidf_ngram_max),
        min_df=cfg.tfidf_min_df,
        max_features=cfg.tfidf_max_features,
        sublinear_tf=True,
        dtype=np.float32,
    )


# ============================================================================
# Sequence encoder (E, B): DeBERTa feature extractor
# ============================================================================
class DebertaEncoder:
    """DeBERTa feature extractor (a pretrained name, or the fine-tuned best checkpoint directory).

    E (embedding layer) and B (transformer encoder) are both inside the model:
    token sequence s_i -> E(s_i) -> B(E_i) -> last hidden states -> pooled vector f_i(DeBERTa).
    Texts are truncated to max_length tokens (padding inside a batch is dynamic and masked, so the
    result equals fixed-length padding). With chunk_long_texts=True, long texts are instead split
    into overlapping windows whose vectors are averaged.
    """

    def __init__(self, model_name: str, max_length: int = 200, stride: int = 64,
                 batch_size: int = 16, pooling: str = "mean", fp16: bool = True,
                 device: Optional[str] = None, cache_dir: Optional[str] = None,
                 chunk_long_texts: bool = False):
        import torch
        from transformers import AutoModel, AutoTokenizer

        self.torch = torch
        self.model_name = str(model_name)
        self.max_length = max_length
        self.stride = stride
        self.batch_size = batch_size
        self.pooling = pooling
        self.cache_dir = Path(cache_dir) if cache_dir else None
        if pooling not in {"mean", "cls"}:
            raise ValueError("pooling must be 'mean' or 'cls'")

        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.use_amp = bool(fp16 and self.device.type == "cuda")
        log.info("Loading encoder %s on %s (fp16=%s)", self.model_name, self.device, self.use_amp)

        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name, use_fast=True)
        self.model = AutoModel.from_pretrained(self.model_name).float().to(self.device).eval()
        self.hidden_size = int(self.model.config.hidden_size)
        self.chunk_requested = chunk_long_texts
        self.chunking = bool(chunk_long_texts and getattr(self.tokenizer, "is_fast", False))
        if chunk_long_texts and not self.chunking:
            log.warning("Fast tokenizer unavailable (install sentencepiece + protobuf); "
                        "long texts will be truncated to %d tokens.", max_length)

    def close(self) -> None:
        del self.model
        gc.collect()
        if self.device.type == "cuda":
            self.torch.cuda.empty_cache()

    def _cache_path(self, texts: Sequence[str]) -> Optional[Path]:
        if self.cache_dir is None:
            return None
        h = hashlib.md5()
        h.update(f"{self.model_name}|{self.max_length}|{self.stride}|{self.pooling}|{self.chunking}".encode())
        for t in texts:
            h.update(t.encode("utf-8", "ignore"))
            h.update(b"\0")
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        return self.cache_dir / f"deberta_{h.hexdigest()}.npy"

    def _forward(self, input_ids, attention_mask):
        torch = self.torch
        try:
            with torch.no_grad():
                if self.use_amp:
                    with torch.autocast(device_type="cuda", dtype=torch.float16):
                        hidden = self.model(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
                else:
                    hidden = self.model(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
                hidden = hidden.float()
                if self.pooling == "cls":
                    return hidden[:, 0]
                mask = attention_mask.unsqueeze(-1).to(hidden.dtype)
                return (hidden * mask).sum(1) / mask.sum(1).clamp(min=1e-9)
        except torch.cuda.OutOfMemoryError:
            if input_ids.size(0) == 1:
                raise
            torch.cuda.empty_cache()
            mid = input_ids.size(0) // 2
            return torch.cat([
                self._forward(input_ids[:mid], attention_mask[:mid]),
                self._forward(input_ids[mid:], attention_mask[mid:]),
            ])

    def encode(self, texts: Sequence[str], desc: str = "DeBERTa") -> np.ndarray:
        texts = list(texts)
        cache = self._cache_path(texts)
        if cache is not None and cache.exists():
            log.info("Loaded cached DeBERTa embeddings: %s", cache.name)
            return np.load(cache)

        n = len(texts)
        kwargs = dict(truncation=True, max_length=self.max_length, padding=False)
        if self.chunking:
            kwargs.update(stride=self.stride, return_overflowing_tokens=True)
        enc = self.tokenizer(texts, **kwargs)
        ids = enc["input_ids"]
        mapping = enc["overflow_to_sample_mapping"] if self.chunking else list(range(n))
        if len(ids) > n:
            log.info("%s: %d texts split into %d windows (texts longer than %d tokens)",
                     desc, n, len(ids), self.max_length)

        order = np.argsort([len(x) for x in ids])  # length-sorted batches = less padding
        sums = np.zeros((n, self.hidden_size), dtype=np.float64)
        counts = np.zeros(n, dtype=np.int64)

        for start in tqdm(range(0, len(order), self.batch_size), desc=desc):
            sel = order[start:start + self.batch_size]
            batch = self.tokenizer.pad({"input_ids": [ids[i] for i in sel]},
                                       padding=True, return_tensors="pt")
            vecs = self._forward(batch["input_ids"].to(self.device),
                                 batch["attention_mask"].to(self.device)).cpu().numpy()
            for row, i in enumerate(sel):
                sums[mapping[i]] += vecs[row]
                counts[mapping[i]] += 1

        emb = (sums / np.maximum(counts, 1)[:, None]).astype(np.float32)
        if cache is not None:
            np.save(cache, emb)
        return emb


# ============================================================================
# Fusion Phi (concatenation) and classifier F
# ============================================================================
def fuse_features(tfidf_X: sparse.spmatrix, deberta_X: np.ndarray) -> sparse.csr_matrix:
    """f(Hybrid) = [f(TF-IDF) || f(DeBERTa)]"""
    return sparse.hstack([tfidf_X.astype(np.float32),
                          sparse.csr_matrix(deberta_X.astype(np.float32))], format="csr")


def build_random_forest(cfg: Config) -> RandomForestClassifier:
    return RandomForestClassifier(
        n_estimators=cfg.n_estimators,
        n_jobs=-1,
        random_state=cfg.seed,
        class_weight=cfg.class_weight,
    )


# ============================================================================
# Performance evaluator P
# ============================================================================
class PerformanceEvaluator:
    """Stores, per system: metrics (macro + weighted), accuracy with 95% CI, report, confusion matrix."""

    def __init__(self):
        self.results: Dict[str, dict] = {}

    def evaluate(self, name: str, y_true: np.ndarray, y_pred: np.ndarray,
                 class_names: List[str]) -> dict:
        labels = list(range(len(class_names)))
        metrics = compute_metrics(y_true, y_pred)
        lo, hi = accuracy_ci(metrics["accuracy"], len(y_true))
        self.results[name] = {
            "n": int(len(y_true)),
            "metrics": metrics,
            "accuracy_ci95": [lo, hi],
            "report": classification_report(y_true, y_pred, labels=labels,
                                            target_names=class_names, zero_division=0),
            "confusion_matrix": confusion_matrix(y_true, y_pred, labels=labels),
        }
        return self.results[name]


# ============================================================================
# One iteration (a fold, or the single holdout split)
# ============================================================================
def run_fold(cfg: Config, fold_id: int, rest_idx: np.ndarray, test_idx: np.ndarray,
             D: pd.DataFrame, y_all: np.ndarray, groups: np.ndarray, use_groups: bool,
             class_names: List[str], le: LabelEncoder, fold_dir: Path,
             shared_deb: Optional[np.ndarray], save_models: bool) -> dict:
    fold_cfg = replace(cfg, seed=cfg.seed + fold_id)
    set_seed(fold_cfg.seed)
    fold_dir.mkdir(parents=True, exist_ok=True)

    # validation carved out of the training portion (prompt-aware)
    rel_train, rel_val = prompt_aware_split(y_all[rest_idx], groups[rest_idx], cfg.val_size,
                                            cfg.seed, use_groups, "validation")
    train_idx, val_idx = rest_idx[rel_train], rest_idx[rel_val]
    if use_groups:
        for a, b, nm in ((train_idx, val_idx, "train/val"), (train_idx, test_idx, "train/test"),
                         (val_idx, test_idx, "val/test")):
            assert not (set(groups[a]) & set(groups[b])), f"Prompt overlap between {nm}"
    log.info("Iteration %d | train %d | validation %d | test %d", fold_id + 1,
             len(train_idx), len(val_idx), len(test_idx))

    texts = D["text"].tolist()
    train_texts = [texts[i] for i in train_idx]
    val_texts = [texts[i] for i in val_idx]
    test_texts = [texts[i] for i in test_idx]
    y_train, y_val, y_test = y_all[train_idx], y_all[val_idx], y_all[test_idx]
    missing = set(range(len(class_names))) - set(np.unique(y_train))
    if missing:
        log.warning("Classes absent from the training split: %s", [class_names[i] for i in sorted(missing)])

    # --- DeBERTa: fine-tune on train, best checkpoint chosen on validation -----------
    encoder_path: Optional[str] = None
    if cfg.finetune:
        ckpt = finetune_deberta(fold_cfg, train_texts, y_train, val_texts, y_val, class_names, fold_dir)
        encoder = DebertaEncoder(str(ckpt), cfg.max_length, cfg.stride, cfg.batch_size, cfg.pooling,
                                 cfg.fp16, cache_dir=None, chunk_long_texts=cfg.chunk_long_texts)
        deb_train = encoder.encode(train_texts, desc="DeBERTa features (train)")
        deb_val = encoder.encode(val_texts, desc="DeBERTa features (val)")
        deb_test = encoder.encode(test_texts, desc="DeBERTa features (test)")
        encoder.close()
        encoder_path = BEST_CKPT_DIRNAME
        if not save_models:
            shutil.rmtree(ckpt, ignore_errors=True)
    else:
        deb_train, deb_val, deb_test = shared_deb[train_idx], shared_deb[val_idx], shared_deb[test_idx]

    # --- TF-IDF fitted on train only ---------------------------------------------------
    tfidf = build_tfidf(fold_cfg)
    tf_train = tfidf.fit_transform(train_texts)
    tf_val, tf_test = tfidf.transform(val_texts), tfidf.transform(test_texts)
    log.info("TF-IDF features: %d", tf_train.shape[1])

    # --- Phi: fusion, F: Random Forest -------------------------------------------------
    feats: Dict[str, Tuple] = {
        "hybrid": (fuse_features(tf_train, deb_train), fuse_features(tf_val, deb_val),
                   fuse_features(tf_test, deb_test)),
    }
    if cfg.compare_baselines:
        feats["tfidf"] = tuple(m.tocsr().astype(np.float32) for m in (tf_train, tf_val, tf_test))
        feats["deberta"] = (deb_train, deb_val, deb_test)

    val_metrics: Dict[str, Dict[str, float]] = {}
    test_pred: Dict[str, np.ndarray] = {}
    models: Dict[str, RandomForestClassifier] = {}
    for name, (Xtr, Xva, Xte) in feats.items():
        rf = build_random_forest(fold_cfg)
        rf.fit(Xtr, y_train)
        models[name] = rf
        val_metrics[name] = compute_metrics(y_val, rf.predict(Xva))
        test_pred[name] = rf.predict(Xte)
        log.info("  [%s] validation %s = %.4f | test accuracy = %.4f", name, cfg.select_metric,
                 val_metrics[name][cfg.select_metric], accuracy_score(y_test, test_pred[name]))

    fold_best = max(val_metrics, key=lambda k: val_metrics[k][cfg.select_metric])
    if save_models:
        joblib.dump({
            "model": models[fold_best], "feature_set": fold_best, "vectorizer": tfidf,
            "label_encoder": le, "encoder_path": encoder_path, "config": asdict(cfg),
        }, fold_dir / "best_model.joblib", compress=3)

    return {"fold": fold_id, "train_idx": train_idx, "val_idx": val_idx, "test_idx": test_idx,
            "y_test": y_test, "val_metrics": val_metrics, "test_pred": test_pred, "fold_best": fold_best}


# ============================================================================
# Resume support: every finished iteration is stored on disk immediately
# ============================================================================
_FP_EXCLUDE = {"output_dir", "data_path", "save_fold_models", "resume", "batch_size", "fp16"}
FOLD_RESULT_NAME = "fold_result.joblib"


def run_fingerprint(cfg: Config, D: pd.DataFrame, y_all: np.ndarray, n_folds: int) -> str:
    """Identifies settings + data. A saved iteration is reused only if this matches exactly."""
    h = hashlib.md5()
    conf = {k: v for k, v in asdict(cfg).items() if k not in _FP_EXCLUDE}
    h.update(json.dumps(conf, sort_keys=True, default=str).encode())
    h.update(str(n_folds).encode())
    for t in D["text"]:
        h.update(t.encode("utf-8", "ignore"))
        h.update(b"\0")
    h.update(np.asarray(y_all).tobytes())
    h.update(np.asarray(D["group"]).tobytes())
    return h.hexdigest()


def save_fold_result(path: Path, fingerprint: str, result: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    joblib.dump({"fingerprint": fingerprint, "result": result}, tmp)
    os.replace(tmp, path)  # atomic: a disconnect never leaves a half-written result


def load_fold_result(path: Path, fingerprint: str, test_idx: np.ndarray) -> Optional[dict]:
    if not path.exists():
        return None
    try:
        saved = joblib.load(path)
    except Exception as e:  # corrupted / partial file
        log.warning("Could not read %s (%s); recomputing that iteration.", path, e)
        return None
    if saved.get("fingerprint") != fingerprint or not np.array_equal(saved["result"]["test_idx"], test_idx):
        log.warning("Saved result %s was produced with different settings or data; recomputing.", path)
        return None
    return saved["result"]


# ============================================================================
# Training / evaluation pipeline
# ============================================================================
def run_training(cfg: Config) -> Path:
    set_seed(cfg.seed)
    out_dir = Path(cfg.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if cfg.select_metric not in METRIC_NAMES:
        raise ValueError(f"select_metric must be one of {METRIC_NAMES}")

    # --- load + preprocess D ---------------------------------------------
    raw = load_dataset(cfg.data_path)
    log.info("Loaded %d rows, columns: %s", len(raw), list(raw.columns))
    text_col = _pick_column(raw, cfg.text_col, TEXT_CANDIDATES, "text", required=True)
    label_col = _pick_column(raw, cfg.label_col, LABEL_CANDIDATES, "label", required=True)
    if cfg.prompt_col and cfg.prompt_col.lower() == "none":
        prompt_col = None
    else:
        prompt_col = _pick_column(raw, cfg.prompt_col, PROMPT_CANDIDATES, "prompt", required=False)
    if prompt_col:
        log.info("Prompt column used for prompt-aware splitting: '%s'", prompt_col)
    use_groups = prompt_col is not None

    D = preprocess_dataset(raw, text_col, label_col, prompt_col, cfg.drop_duplicates)

    le = LabelEncoder()
    y_all = le.fit_transform(D["label"].to_numpy())
    class_names = [str(c) for c in le.classes_]
    if len(class_names) < 2:
        raise ValueError("At least two classes are required.")
    log.info("Classes (%d): %s", len(class_names), class_names)
    counts = np.bincount(y_all)
    if counts.min() < 3:
        log.warning("Some classes have fewer than 3 samples: %s",
                    {class_names[i]: int(c) for i, c in enumerate(counts) if c < 3})
    groups = D["group"].to_numpy()

    # --- evaluation protocol -----------------------------------------------
    cv_mode = cfg.cv_folds >= 2
    if cv_mode:
        folds = make_cv_folds(y_all, groups, cfg.cv_folds, cfg.seed, use_groups)
        log.info("Protocol: prompt-aware %d-fold cross-validation (every sample tested once)", len(folds))
    else:
        folds = [prompt_aware_split(y_all, groups, cfg.test_size, cfg.seed, use_groups, "test")]
        log.info("Protocol: single prompt-aware holdout split (test share %.0f%%)", cfg.test_size * 100)

    def fold_dir_of(k: int) -> Path:
        return (out_dir / f"fold_{k + 1:02d}") if cv_mode else out_dir

    # --- resume: reuse iterations that were already finished and saved ----------------
    fingerprint = run_fingerprint(cfg, D, y_all, len(folds))
    saved: Dict[int, dict] = {}
    if cfg.resume:
        for k, (_, test_idx) in enumerate(folds):
            r = load_fold_result(fold_dir_of(k) / FOLD_RESULT_NAME, fingerprint, test_idx)
            if r is not None:
                saved[k] = r
        if saved:
            log.info("Resume: %d/%d iteration(s) already finished and will be skipped: %s",
                     len(saved), len(folds), sorted(k + 1 for k in saved))

    # frozen DeBERTa: embed every text once and reuse across iterations
    shared_deb: Optional[np.ndarray] = None
    if not cfg.finetune and len(saved) < len(folds):
        log.info("Fine-tuning disabled: using the pretrained DeBERTa as a frozen feature extractor.")
        enc = DebertaEncoder(cfg.model_name, cfg.max_length, cfg.stride, cfg.batch_size, cfg.pooling,
                             cfg.fp16, cache_dir=str(out_dir / "embedding_cache"),
                             chunk_long_texts=cfg.chunk_long_texts)
        shared_deb = enc.encode(D["text"].tolist(), desc="DeBERTa features (all)")
        enc.close()

    # --- run every iteration -------------------------------------------------
    results: List[dict] = []
    for k, (rest_idx, test_idx) in enumerate(folds):
        log.info("=" * 20 + f" Iteration {k + 1}/{len(folds)} " + "=" * 20)
        if k in saved:
            log.info("Iteration %d: loaded saved result (skipping training).", k + 1)
            results.append(saved[k])
            continue
        res = run_fold(cfg, k, rest_idx, test_idx, D, y_all, groups, use_groups, class_names,
                       le, fold_dir_of(k), shared_deb, save_models=(not cv_mode) or cfg.save_fold_models)
        save_fold_result(fold_dir_of(k) / FOLD_RESULT_NAME, fingerprint, res)  # persisted immediately
        results.append(res)

    candidates = list(results[0]["test_pred"].keys())

    # --- pooled test evaluation: every sample evaluated exactly once ------------------
    y_true_all = np.concatenate([r["y_test"] for r in results])
    test_idx_all = np.concatenate([r["test_idx"] for r in results])
    fold_of = np.concatenate([np.full(len(r["test_idx"]), r["fold"] + 1) for r in results])
    evaluator = PerformanceEvaluator()
    for name in candidates:
        evaluator.evaluate(name, y_true_all, np.concatenate([r["test_pred"][name] for r in results]),
                           class_names)

    # --- per-iteration test metrics ---------------------------------------------------
    rows = []
    for r in results:
        for name in candidates:
            rows.append({"fold": r["fold"] + 1, "candidate": name, "n_test": len(r["test_idx"]),
                         **compute_metrics(r["y_test"], r["test_pred"][name])})
    fold_df = pd.DataFrame(rows)
    fold_df.to_csv(out_dir / "fold_metrics.csv", index=False)

    # --- Q: best model = best mean VALIDATION score across iterations -----------------
    val_mean = {name: {m: float(np.mean([r["val_metrics"][name][m] for r in results]))
                       for m in METRIC_NAMES} for name in candidates}
    best_name = max(candidates, key=lambda nm: val_mean[nm][cfg.select_metric])
    log.info("Best model Q: '%s' (mean validation %s = %.4f)", best_name, cfg.select_metric,
             val_mean[best_name][cfg.select_metric])

    # --- statistical testing + artefacts -------------------------------------------------
    sig = significance_table(evaluator.results)
    if len(sig):
        sig.to_csv(out_dir / "significance.csv", index=False)

    metrics_out = {
        "protocol": f"prompt-aware {len(folds)}-fold CV" if cv_mode else "prompt-aware holdout",
        "n_iterations": len(folds),
        "n_evaluated_test_instances": int(len(y_true_all)),
        "best_model": best_name,
        "selected_on": f"mean validation {cfg.select_metric} across iterations",
        "validation_mean": val_mean,
        "test_pooled": {nm: {**r["metrics"], "n": r["n"], "accuracy_ci95": r["accuracy_ci95"]}
                        for nm, r in evaluator.results.items()},
        "significance_5pct": sig.to_dict(orient="records"),
    }
    if len(folds) > 1:
        agg = fold_df.groupby("candidate")[list(METRIC_NAMES)].agg(["mean", "std"])
        metrics_out["test_per_fold_mean_std"] = {
            nm: {m: {"mean": float(agg.loc[nm, (m, "mean")]), "std": float(agg.loc[nm, (m, "std")])}
                 for m in METRIC_NAMES} for nm in candidates}
    (out_dir / "metrics.json").write_text(json.dumps(metrics_out, indent=2))

    (out_dir / "classification_report.txt").write_text("\n\n".join(
        f"=== TEST (pooled, n={r['n']}): {nm} ===\n{r['report']}" for nm, r in evaluator.results.items()))
    pd.DataFrame(evaluator.results[best_name]["confusion_matrix"], index=class_names,
                 columns=class_names).to_csv(out_dir / "confusion_matrix_test.csv")
    pd.DataFrame({
        "orig_index": D["orig_index"].iloc[test_idx_all].to_numpy(),
        "fold": fold_of,
        "group": groups[test_idx_all],
        "true_label": le.inverse_transform(y_true_all),
        "pred_label": le.inverse_transform(np.concatenate([r["test_pred"][best_name] for r in results])),
    }).to_csv(out_dir / "test_predictions.csv", index=False)

    split_df = D[["orig_index", "group"]].copy()
    if cv_mode:
        split_df["test_fold"] = 0
        split_df.loc[test_idx_all, "test_fold"] = fold_of
    else:
        split_df["split"] = "train"
        split_df.loc[results[0]["val_idx"], "split"] = "val"
        split_df.loc[results[0]["test_idx"], "split"] = "test"
    split_df.to_csv(out_dir / "split_assignments.csv", index=False)
    (out_dir / "run_config.json").write_text(json.dumps(asdict(cfg), indent=2))

    # --- console summary --------------------------------------------------------------
    summary = pd.DataFrame([{
        "system": nm,
        "accuracy": r["metrics"]["accuracy"],
        "acc_95CI": f"[{r['accuracy_ci95'][0]:.4f}, {r['accuracy_ci95'][1]:.4f}]",
        "precision_macro": r["metrics"]["precision_macro"], "precision_wtd": r["metrics"]["precision_weighted"],
        "recall_macro": r["metrics"]["recall_macro"], "recall_wtd": r["metrics"]["recall_weighted"],
        "f1_macro": r["metrics"]["f1_macro"], "f1_wtd": r["metrics"]["f1_weighted"],
        f"val_{cfg.select_metric}": val_mean[nm][cfg.select_metric],
    } for nm, r in evaluator.results.items()]).round(4)
    print("\n" + "=" * 78)
    print(f"Protocol: {metrics_out['protocol']} | evaluated test instances: {len(y_true_all)}")
    print(f"Best model (selected on validation): {best_name}\n")
    print(summary.to_string(index=False))
    if len(sig):
        print("\nSignificance at the 5% level (non-overlapping 95% CIs):")
        print(sig[["system_a", "system_b", "intervals_overlap", "significantly_different_5pct"]]
              .to_string(index=False))
    print(f"\nResults saved to {out_dir.resolve()}")
    return out_dir


# ============================================================================
# Inference: new text -> Q -> predicted label
# ============================================================================
class HybridPredictor:
    def __init__(self, model_dir: str, device: Optional[str] = None):
        model_dir_p = Path(model_dir)
        bundle = joblib.load(model_dir_p / "best_model.joblib")
        self.model: RandomForestClassifier = bundle["model"]
        self.feature_set: str = bundle["feature_set"]
        self.tfidf: TfidfVectorizer = bundle["vectorizer"]
        self.le: LabelEncoder = bundle["label_encoder"]
        self.cfg = bundle["config"]
        self.encoder: Optional[DebertaEncoder] = None
        if self.feature_set in {"hybrid", "deberta"}:
            rel = bundle.get("encoder_path")
            source = str(model_dir_p / rel) if rel else self.cfg["model_name"]
            self.encoder = DebertaEncoder(source, self.cfg["max_length"], self.cfg["stride"],
                                          self.cfg["batch_size"], self.cfg["pooling"],
                                          self.cfg["fp16"], device=device,
                                          chunk_long_texts=self.cfg.get("chunk_long_texts", False))

    def _features(self, texts: Sequence[str]):
        cleaned = [clean_text(t) for t in texts]
        tf = self.tfidf.transform(cleaned) if self.feature_set in {"hybrid", "tfidf"} else None
        dbt = self.encoder.encode(cleaned, desc="DeBERTa") if self.encoder is not None else None
        if self.feature_set == "hybrid":
            return fuse_features(tf, dbt)
        if self.feature_set == "tfidf":
            return tf.tocsr().astype(np.float32)
        return dbt

    def predict(self, texts: Sequence[str]) -> np.ndarray:
        return self.le.inverse_transform(self.model.predict(self._features(texts)))

    def predict_proba(self, texts: Sequence[str]) -> pd.DataFrame:
        proba = self.model.predict_proba(self._features(texts))
        cols = [str(c) for c in self.le.inverse_transform(self.model.classes_)]
        return pd.DataFrame(proba, columns=cols)


def run_prediction(args: argparse.Namespace) -> None:
    predictor = HybridPredictor(args.model_dir)
    if args.text:
        labels = predictor.predict(args.text)
        for t, l in zip(args.text, labels):
            print(f"{l}\t{t[:100]}")
        return
    if not args.input:
        raise SystemExit("Provide --text or --input.")
    df = load_dataset(args.input)
    text_col = _pick_column(df, args.text_col, TEXT_CANDIDATES, "text", required=True)
    df["predicted_label"] = predictor.predict(df[text_col].tolist())
    out_path = Path(args.output or (Path(args.input).with_suffix("").as_posix() + "_predictions.csv"))
    df.to_csv(out_path, index=False)
    log.info("Wrote predictions to %s", out_path)


# ============================================================================
# CLI
# ============================================================================
def build_parser() -> argparse.ArgumentParser:
    d = Config()
    p = argparse.ArgumentParser(description="Hybrid TF-IDF + fine-tuned DeBERTa + Random Forest")
    sub = p.add_subparsers(dest="command", required=True)

    t = sub.add_parser("train", help="Run the full pipeline: preprocess, split/CV, fine-tune, fuse, train, validate, test, save")
    t.add_argument("--data", required=True, help="CSV/TSV/XLSX/JSON/JSONL/Parquet file")
    t.add_argument("--text-col"); t.add_argument("--label-col")
    t.add_argument("--prompt-col", help="column used for prompt-aware splitting ('none' to disable)")
    t.add_argument("--output-dir", default=d.output_dir)
    t.add_argument("--cv-folds", type=int, default=d.cv_folds,
                   help="0 = single 80:20 holdout (default); e.g. 10 = prompt-aware 10-fold cross-validation")
    t.add_argument("--no-resume", action="store_true",
                   help="ignore saved iterations in --output-dir and recompute everything")
    t.add_argument("--keep-fold-models", action="store_true",
                   help="CV mode: keep each fold's model and fine-tuned checkpoint (large)")
    t.add_argument("--test-size", type=float, default=d.test_size, help="holdout mode: share of D used for testing")
    t.add_argument("--val-size", type=float, default=d.val_size, help="share of the training portion used for validation")
    t.add_argument("--seed", type=int, default=d.seed)
    t.add_argument("--keep-duplicates", action="store_true")
    t.add_argument("--tfidf-max-features", type=int, default=d.tfidf_max_features)
    t.add_argument("--tfidf-ngram-max", type=int, default=d.tfidf_ngram_max, help="2 = unigrams + bigrams")
    t.add_argument("--tfidf-min-df", type=int, default=d.tfidf_min_df)
    t.add_argument("--model-name", default=d.model_name)
    t.add_argument("--max-length", type=int, default=d.max_length, help="DeBERTa token length (default 200)")
    t.add_argument("--chunk-long-texts", action="store_true",
                   help="average overlapping windows for texts longer than --max-length instead of truncating")
    t.add_argument("--stride", type=int, default=d.stride)
    t.add_argument("--batch-size", type=int, default=d.batch_size, help="feature-extraction batch size")
    t.add_argument("--pooling", choices=["mean", "cls"], default=d.pooling)
    t.add_argument("--no-fp16", action="store_true")
    t.add_argument("--no-finetune", action="store_true", help="use frozen pretrained DeBERTa instead of fine-tuning")
    t.add_argument("--epochs", type=int, default=d.ft_epochs)
    t.add_argument("--lr", type=float, default=d.ft_lr)
    t.add_argument("--ft-batch-size", type=int, default=d.ft_batch_size)
    t.add_argument("--grad-accum", type=int, default=d.ft_grad_accum)
    t.add_argument("--weight-decay", type=float, default=d.ft_weight_decay)
    t.add_argument("--warmup-ratio", type=float, default=d.ft_warmup_ratio)
    t.add_argument("--patience", type=int, default=d.ft_patience, help="early-stopping patience (epochs)")
    t.add_argument("--n-estimators", type=int, default=d.n_estimators)
    t.add_argument("--class-weight", choices=["balanced"], default=None)
    t.add_argument("--compare-baselines", action="store_true",
                   help="also evaluate TF-IDF-only and DeBERTa-only forests on identical partitions")
    t.add_argument("--select-metric", default=d.select_metric, choices=METRIC_NAMES)

    r = sub.add_parser("predict", help="Predict labels for new text with a saved model")
    r.add_argument("--model-dir", required=True, help="output dir (holdout) or a fold_XX dir (CV with --keep-fold-models)")
    r.add_argument("--text", nargs="+", help="one or more raw texts")
    r.add_argument("--input", help="file with texts to label")
    r.add_argument("--text-col")
    r.add_argument("--output", help="output CSV (default: <input>_predictions.csv)")
    return p


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = build_parser().parse_args(argv)
    if args.command == "train":
        cfg = Config(
            data_path=args.data, text_col=args.text_col, label_col=args.label_col,
            prompt_col=args.prompt_col, output_dir=args.output_dir, cv_folds=args.cv_folds,
            save_fold_models=args.keep_fold_models, resume=not args.no_resume, test_size=args.test_size,
            val_size=args.val_size, seed=args.seed, drop_duplicates=not args.keep_duplicates,
            tfidf_max_features=args.tfidf_max_features, tfidf_ngram_max=args.tfidf_ngram_max,
            tfidf_min_df=args.tfidf_min_df, model_name=args.model_name,
            max_length=args.max_length, chunk_long_texts=args.chunk_long_texts, stride=args.stride,
            batch_size=args.batch_size, pooling=args.pooling, fp16=not args.no_fp16,
            finetune=not args.no_finetune, ft_epochs=args.epochs, ft_lr=args.lr,
            ft_batch_size=args.ft_batch_size, ft_grad_accum=args.grad_accum,
            ft_weight_decay=args.weight_decay, ft_warmup_ratio=args.warmup_ratio,
            ft_patience=args.patience, n_estimators=args.n_estimators,
            class_weight=args.class_weight, compare_baselines=args.compare_baselines,
            select_metric=args.select_metric,
        )
        run_training(cfg)
    else:
        run_prediction(args)


if __name__ == "__main__":
    main()
