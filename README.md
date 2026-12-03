# SemEval 2027 Task 9 — English Subtask 1

This project predicts zero or more of the 14 framing labels for each supplied paragraph. The primary metric is **Micro F1**, including the official scorer's implicit `None` class. A label-free paragraph is written with an empty label field. `None` is never written as a prediction label.

Task: <https://propaganda.math.unipd.it/semeval2027task9/>. Model source: <https://huggingface.co/microsoft/deberta-v3-large>. A model cannot be guaranteed to achieve the best leaderboard score before it is trained and evaluated. Local scores are not Codabench scores.

## Current artifacts

- `outputs/submission_baseline_en_dev.zip`: actually trained CPU baseline predictions for the **English development phase**, 558 rows. Contains exactly `subtask_1_best_prediction.txt` at the ZIP root. This is a benchmark, not the final transformer model.
- `reports/baseline_results.json`: validation selection and untouched article-disjoint local test results. Baseline local test Micro F1 **0.302419**, Macro F1 **0.209031**.
- `colab/SemEval2027_Run_Once.ipynb`: self-contained notebook with **one runnable code cell**, embedding English text data, code and the official development target. `SemEval2027_English.ipynb` is the same updated notebook. `SemEval2027_Run_Once.py` is an equivalent standalone runner for an existing Colab session.
- `reports/data_audit.json`: exact data provenance, counts, offset mismatches, duplicate and annotation-conflict resolution.
- `models/baseline/model.joblib`: fitted CPU model. Only load model files you trust.

Transformer status and measured results are recorded in `reports/transformer_results.json` only after a real run completes. Its final submission is `outputs/submission_en_dev.zip`; do not confuse the notebook or training bundle ZIP with the predictions ZIP.

## Data and evaluation

The curated dataset is in `data/english/`. It contains **1,288 paragraphs from 150 articles**, including **258 empty-label paragraphs**. It includes English ST1 initial and second-release training annotations. All 113 English trial paragraphs were duplicates of released training paragraphs and were deduplicated. Where trial annotations conflicted with the newer revised training release, the revised release wins; the conflict is logged.

There are **558 development paragraphs from 55 articles**. Their exact document names and offsets come from `dev-target.tsv`. The file named `subtask-1-annotations-for-subtask-2b-participant.txt` is deliberately excluded: those are development gold text labels supplied for another subtask. No development labels enter training, tuning or scoring here. Training documents containing `TEST` in their historical filename are still released training data, not the current prediction target.

Offsets refer to Unicode character positions, with exclusive end offsets. Raw CRLF line endings are preserved: newline conversion changes offsets. Some released training offsets do not match their companion paragraph text. Training uses the organizer-supplied companion paragraph text and logs every mismatch; the original keys are preserved. All 558 development offsets were checked against paragraph boundaries in their original articles.

`split.json` contains fixed article-grouped partitions: 896 training, 221 validation/calibration, 171 untouched local test paragraphs. Articles sharing a long paragraph or normalized title are kept together. Splitting individual paragraphs randomly would allow article context to leak. Validation selects hyperparameters, epoch, threshold and ensemble. The test is evaluated after selection; test scores are not used to choose the submitted system.

The initial release lacks no-frame examples and is less representative than later data. Rare labels and the small number of articles limit score reliability. Macro F1 and per-label support are reported alongside Micro F1.

## GPU training in Colab

1. In Colab choose **File → Open notebook → Upload** and select `colab/SemEval2027_Run_Once.ipynb`. Use the notebook-opening menu, not the left Files panel preview.
2. Choose **Runtime → Change runtime type → T4 GPU**. An available CUDA GPU and Internet access to PyPI/Hugging Face are required.
3. Run its **single code cell**. Configuration and every required step are in that one cell, so `PROFILE` does not depend on another cell. Failed training stops before scoring and downloads. No separate corpus upload is needed. Keep the notebook private under the corpus terms.

The setup checks now include a small randomly initialized DeBERTa backward-pass regression test on the available GPU (or CPU locally). It uses relative attention, frozen vocabulary embeddings, weighted BCE and two accumulated micro-batches, and compares gradients with checkpointing disabled. Training uses explicit non-reentrant activation checkpointing (`use_reentrant=False`) to avoid the reported shared-graph second-backward failure. No `retain_graph=True` workaround is used. TensorFlow/Flax imports are disabled in this PyTorch-only training process.
4. The competition profile fine-tunes `microsoft/deberta-v3-base` twice (unweighted and weighted BCE, different seeds) and `microsoft/deberta-v3-large` once (weighted BCE). Each starts from the original pretrained model. It uses mixed precision, gradient accumulation to effective batch 16, clipping, warmup, cosine learning-rate decay, and early stopping. Base runs use up to seven epochs and large up to six. Micro-batches are 2/2/1 and input length defaults to 256. The vocabulary embeddings stay frozen to save optimizer memory, while encoder, pooler and classifier are fine-tuned. The new classification head has a higher learning rate. Weighted BCE uses square-root inverse label frequency capped at 3, calculated from training rows only. Paragraph text gets priority over a short title; long paragraphs retain their beginning and end.
5. Each epoch is scored using the official Micro F1 definition. A single global sigmoid threshold is calibrated on validation data. This is less prone to overfitting than 14 thresholds on only 221 validation examples. The best individual model, the top-two average and the full average compete on validation Micro F1. Ensembling is selected only if it helps validation.
6. The chosen recipe is refitted on all allowed training paragraphs for its validation-selected epoch count. Predictions are generated for the official development keys. The same code cell then runs the supplied scorer and downloads `submission_en_dev.zip` and `training_reports.zip`.

The cell prints Micro F1, Macro F1, and **exact-match accuracy** on held-out local test articles. Exact-match accuracy counts a paragraph as correct only if its entire predicted label set matches the gold labels. Micro F1 is the competition ranking metric. The report ZIP includes `reports/metrics_summary.csv`, `reports/transformer_results.json`, and setup/training logs. If downloads are blocked, retrieve the files from Colab's Files panel under `/content/semeval_english_v2/`. A 0.50+ score is a target, not a guaranteed outcome. The runner explicitly reports when its local Micro F1 is below that target.

Several fine-tuning runs and refits can take hours on a free T4. Actual time depends on allocation, model downloads and selected epochs. Completed runs are reused. Interrupted runs resume from the last completed epoch, including optimizer, scheduler and scaler state. Checkpoints must remain in the same session or be preserved in user-owned persistent storage. Recipe/data fingerprints prevent accidental reuse of incompatible checkpoints. Each finished candidate also produces a provisional ZIP under `outputs/candidates/`; these use only the training partition before full-data refit. Choose `PROFILE = 'balanced'` for the two base runs, or `'quick'` for two smaller models. Do not tune on hidden evaluation labels.

Save `models/deberta_v2_256/final/` **and** `models/deberta_v2_256/inference.json` before Colab expires to reuse the models. Set `DOWNLOAD_WEIGHTS = True` in the notebook for an optional several-GB model download. Weights are not inside the submission ZIP. The command-line default output directory is `models/deberta_v2`; the generated notebook uses a length-specific directory.

## Run locally in VS Code / PowerShell

Python 3.11 or 3.12 is recommended. This machine's `python` alias was broken; a real installed interpreter was found at the path below. Use its full path if needed:

```powershell
& 'C:\Users\NEW USER\AppData\Local\Python\pythoncore-3.11-64\python.exe' -m venv .venv
& .\.venv\Scripts\python.exe -m pip install -r requirements.txt
& .\.venv\Scripts\python.exe -m unittest discover -s tests -v
& .\.venv\Scripts\python.exe -m framing.baseline
```

For GPU fine-tuning, install the appropriate CUDA-enabled PyTorch from <https://pytorch.org/get-started/locally/> and the remaining GPU dependencies, then:

```powershell
& .\.venv\Scripts\python.exe -m pip install -r requirements-gpu.txt
& .\.venv\Scripts\python.exe -u -m framing.train_gpu --profile competition
```

The curated data and split are already prepared. To restore the original packages and rebuild:

```powershell
& .\.venv\Scripts\python.exe tools/restore_originals.py
& .\.venv\Scripts\python.exe -m framing.prepare
& .\.venv\Scripts\python.exe -m framing.split
& .\.venv\Scripts\python.exe tools/build_colab.py
```

## Create a ZIP for a future target

Use the participant file and raw English articles from the phase you intend to enter. A development ZIP will not match a future evaluation target. With saved transformer weights and a GPU:

```powershell
& .\.venv\Scripts\python.exe -m framing.predict --model models/deberta_v2_256/inference.json --articles path/to/EN/raw-documents --target path/to/subtask-1-participant.txt --zip outputs/submission_en.zip
```

To validate and package an existing prediction file:

```powershell
& .\.venv\Scripts\python.exe -m framing.package --predictions outputs/subtask_1_best_prediction.txt --target data/english/dev-target.tsv --output outputs/submission_en_dev.zip
& .\.venv\Scripts\python.exe official/scorer-subtask-1.py -p outputs/subtask_1_best_prediction.txt -f data/english/labels.txt
```

The packager verifies valid labels, unique keys, exact row count, target order, one root-level prediction file and ZIP integrity. These checks establish format validity; only the organizers can report hidden development/evaluation scores. The official scorer's no-gold mode checks label syntax but cannot check target completeness, which is why the additional key validation matters.

Upload **one prediction ZIP** under **Subtask 1 — English**, select the matching development phase, then click **Submit**. Register and obtain organizer approval first if required. Add the finished submission to the leaderboard through Codabench. This project does not submit automatically.

## Files and cleanup

`framing/` holds data preparation, metrics, splitting, baseline, GPU training, inference and ZIP validation. `official/` contains the supplied unchanged ST1 scorer. `tests/` checks scorer parity, CRLF handling, ZIP rules and data isolation. `reports/` contains audit and evaluation evidence. The active dataset contains English text only.

Original multilingual ZIP packages are retained in `_original_archives/` for recovery. Their redundant extracted directories were removed only after all 5,952 extracted files matched archive size and CRC, and all archive integrity checks passed. They are excluded from all training and from the Colab notebook. `tools/restore_originals.py` restores the original directory layout if needed. No model weights were present in the supplied starter kit, so its model config files alone cannot perform inference.
