# SemEval 2027 Task 9 — English Subtask 1

This project predicts zero or more of the 14 framing labels for each supplied paragraph. The primary metric is **Micro F1**, including the official scorer's implicit `None` class. A label-free paragraph is written with an empty label field. `None` is never written as a prediction label.

Task: <https://propaganda.math.unipd.it/semeval2027task9/>. Model source: <https://huggingface.co/microsoft/deberta-v3-large>. A model cannot be guaranteed to achieve the best leaderboard score before it is trained and evaluated. Local scores are not Codabench scores.

## Current artifacts

- `outputs/submission_baseline_en_dev.zip`: actually trained CPU baseline predictions for the **English development phase**, 558 rows. Contains exactly `subtask_1_best_prediction.txt` at the ZIP root. This is a benchmark, not the final transformer model.
- `reports/baseline_results.json`: validation selection and untouched article-disjoint local test results. Baseline local test Micro F1 **0.302419**, Macro F1 **0.209031**.
- `colab/SemEval2027_English.ipynb`: self-contained GPU training notebook, embedding only English text data, code and the official development target. Its final cells download the transformer submission and training reports after training completes.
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

1. In Colab choose **File → Upload notebook** and select `colab/SemEval2027_English.ipynb`.
2. Choose **Runtime → Change runtime type → T4 GPU**. An available CUDA GPU and Internet access to PyPI/Hugging Face are required.
3. Choose **Runtime → Run all**. No separate corpus upload is needed: the English-only data is embedded in the notebook. Keep it private under the corpus terms.
4. The competition profile independently fine-tunes `microsoft/deberta-v3-base` with two seeds/learning rates and `microsoft/deberta-v3-large` once. Each starts from the original pretrained model, uses supervised multi-label BCE, mixed precision, gradient accumulation, clipping, warmup, cosine learning-rate decay, and early stopping. Runs use up to six epochs. Paragraph text gets priority over a short title; long paragraphs retain both their beginning and end.
5. Each epoch is scored using the official Micro F1 definition. A single global sigmoid threshold is calibrated on validation data. This is less prone to overfitting than 14 thresholds on only 221 validation examples. The best individual model, the top-two average and the full average compete on validation Micro F1. Ensembling is selected only if it helps validation.
6. The chosen recipe is refitted on all allowed training paragraphs for its validation-selected epoch count. Predictions are then generated for the official development keys. The final cells check the supplied scorer and download `submission_en_dev.zip` and `training_reports.zip`.

Several full fine-tuning runs and refits can take hours on a free T4. Actual time depends on allocation, model downloads and selected epochs. A GPU quota interruption may require another session. Completed runs in the same session are reused; an interrupted individual run restarts. Use `--profile quick` for two DeBERTa-v3-small experiments when compute is limited; this changes the candidate set and offers no accuracy guarantee. Do not repeatedly train the same model on development predictions or tune on hidden evaluation scores.

Save `models/deberta/final/` **and** `models/deberta/inference.json` before Colab expires if you want to reuse the models. Weights are not stored inside the submission ZIP. Preserve this folder structure for inference.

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
& .\.venv\Scripts\python.exe -m framing.predict --articles path/to/EN/raw-documents --target path/to/subtask-1-participant.txt --zip outputs/submission_en.zip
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
