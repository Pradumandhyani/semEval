# SemEval 2027 Task 9: English Subtask 1

The submitted English development result is **Micro-F1 0.39530** and
**Macro-F1 0.29381**, as reported by the user from the competition evaluator
on 4 December 2026. These are F1 scores, not accuracy.

The final system averages predictions from **RoBERTa-large** (paragraph input,
5 refit epochs) and **DeBERTa-v3-base** (article title plus paragraph,
4 refit epochs), with weights **0.5 / 0.5**. Both were fully fine-tuned with
BCE on an NVIDIA H100. Maximum sequence length is 512. The saved
14 per-label thresholds and temperature 1.0 are in `reports/final/inference.json`.
Model, epoch, threshold and ensemble selection used validation data.

## Files to use

| Purpose | File or directory |
| --- | --- |
| Exact submitted ZIP, 558 English paragraphs | `outputs/submission_h100_en_dev.zip` |
| Readable submitted predictions | `outputs/subtask_1_best_prediction.txt` |
| User-reported competition scores and artifact hashes | `reports/final/official_scores.json` |
| Local evaluation and selected ensemble | `reports/final/transformer_results.json` |
| Selected model metadata, recipes and training log | `reports/final/` |
| Original GPU report archive | `reports/training_reports_h100.zip` |
| Single uploadable GPU launcher, with English data embedded | `colab/SemEval2027_Run_Once_Fixed.py` |
| UPES GPU submission script | `tools/submit_upes_h100.pbs` |
| Training, calibration, inference and packaging code | `framing/` |
| English training/development inputs and original fixed split | `data/english/` |
| Official scorer and regression checks | `official/`, `tests/` |

Submit the prediction ZIP to **English, Subtask 1, development**. A target with
670 `PT_` paragraphs belongs to Portuguese and does not match this ZIP.
The ZIP contains exactly one root file, `subtask_1_best_prediction.txt`.

The report's article-grouped validation Micro-F1 is 0.41642, and its local
diagnostic test Micro-F1 is 0.31752. Those use different evaluation data from
the user-reported competition score above. The previously inspected local
test is not a fresh final holdout.

## Run and reproduce

Follow [GPU_RUN_GUIDE.md](GPU_RUN_GUIDE.md) for the server commands,
download paths and saved-model inference. Upload only the standalone launcher
to run the pipeline on the GPU cluster. Running training again is unnecessary
for resubmitting the existing ZIP.

**The trained transformer weights remain on the GPU server.** The local
report archive contains metadata, not those weights. Exact prediction
reproduction requires downloading the two selected checkpoint directories
and their `inference.json`; the guide lists the commands. Retraining can
produce different predictions and scores.

The TF-IDF baseline and its cache remain in `models/baseline_v3/` and
`reports/baseline_v3/` because they participate in the validation comparison.
`framing/train_gpu.py` supplies shared dataset/loading functions used by the
current trainer. These supporting files are needed even though the submitted
ensemble contains two transformers.

The curated data contains 1,288 labeled paragraphs, including 258 valid
no-frame examples, and 558 unlabeled development paragraphs. The fixed split
contains 896 training, 221 validation and 171 local test paragraphs. Raw
article line endings and target offsets are preserved. Data provenance and
audit evidence remain in `reports/data_audit.json` and
`reports/gpu_v3_data_audit.json`.

To check the source locally in PowerShell:

```powershell
& .\.venv\Scripts\python.exe -m unittest discover -s tests -v
& .\.venv\Scripts\python.exe -m framing.audit
```

After editing the source, regenerate the single uploadable launcher:

```powershell
& .\.venv\Scripts\python.exe tools/build_colab.py
```

Duplicate notebooks/runners, superseded baseline submissions, temporary
selection reviews, multilingual source archives and archive-restoration
utilities are in `_cleanup_archive/2026-12-04/` for recovery. They are excluded
from the active project and generated GPU launcher. The prepared English
corpus, submitted ZIP and downloaded GPU report archive were retained.
This cleanup does not change files on the GPU server. Keep the embedded
corpus and model files private where required by the dataset terms.
