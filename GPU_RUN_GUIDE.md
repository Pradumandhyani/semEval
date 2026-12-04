# Run the submitted English H100 pipeline

Current user-reported competition result: **Micro-F1 0.39530, Macro-F1 0.29381**.
The existing `outputs/submission_h100_en_dev.zip` is ready for English
Subtask 1 development. It needs no further training or packaging.

## Preserve the exact trained models

The local ZIP and reports are already downloaded. The selected transformer
weights are still under `/home/lakshay.sharma/semeval_gpu_v3/` on the server.
Only these two final checkpoints and their metadata are needed for inference:

```text
models/h100_v5_512/inference.json
models/h100_v5_512/final/full_roberta_large_bce/epoch_5/
models/h100_v5_512/final/full_base_bce_title/epoch_4/
```

To download them, run in Windows PowerShell:

```powershell
New-Item -ItemType Directory -Force "D:\PHD\RM\semEval\models\h100_v5_512\final\full_roberta_large_bce"
New-Item -ItemType Directory -Force "D:\PHD\RM\semEval\models\h100_v5_512\final\full_base_bce_title"
scp lakshay.sharma@10.16.1.50:/home/lakshay.sharma/semeval_gpu_v3/models/h100_v5_512/inference.json "D:\PHD\RM\semEval\models\h100_v5_512\inference.json"
scp -r lakshay.sharma@10.16.1.50:/home/lakshay.sharma/semeval_gpu_v3/models/h100_v5_512/final/full_roberta_large_bce/epoch_5 "D:\PHD\RM\semEval\models\h100_v5_512\final\full_roberta_large_bce\"
scp -r lakshay.sharma@10.16.1.50:/home/lakshay.sharma/semeval_gpu_v3/models/h100_v5_512/final/full_base_bce_title/epoch_4 "D:\PHD\RM\semEval\models\h100_v5_512\final\full_base_bce_title\"
```

These downloads include several GB of model weights. Metadata copied into
`reports/final/` is a record of the run and cannot replace the weights.
The remote training project and its existing checkpoints have not been cleaned.

## Run training again on UPES

The following reproduces the H100 experiment and selection workflow. It
resumes compatible completed/partial runs in the same project directory.
A newly trained model is not guaranteed to reproduce the submitted score.

Upload the single launcher from Windows CMD or PowerShell:

```text
scp "D:\PHD\RM\semEval\colab\SemEval2027_Run_Once_Fixed.py" lakshay.sharma@10.16.1.50:~/
ssh lakshay.sharma@10.16.1.50
```

On `mgmt01`, prepare dependencies and model downloads using the existing
Conda environment. Preparation does not train on the login node:

```bash
source /home/soft/anaconda3/etc/profile.d/conda.sh
conda activate "$HOME/semeval-conda"
python "$HOME/SemEval2027_Run_Once_Fixed.py" --project-dir "$HOME/semeval_gpu_v3" --profile h100 --prepare-only
```

After `PREPARATION_COMPLETE`, submit the offline GPU job. This is the host
selection that successfully ran the recorded H100 experiment:

```bash
qsub -l select=1:ncpus=5:ngpus=1:mem=32gb:host=gpu01 "$HOME/semeval_gpu_v3/tools/submit_upes_h100.pbs"
qstat -u "$USER"
tail -F "$HOME/semeval_gpu_v3/reports/h100_training.log"
```

Ctrl+C stops viewing the log. A PBS job continues independently of the SSH
connection. If the application log has not appeared, inspect
`~/semeval_h100_job.log` and `qstat -xf JOB_ID`.

The H100 profile compares six full-fine-tuning BCE candidates and the TF-IDF
baseline, uses the preserved article-grouped split, and selects calibration
and ensemble weights on validation only. It uses length 512, BF16 on H100,
dynamic padding and periodic resumable checkpoints. The selected system is
refitted on all released labeled training paragraphs for development inference.
Existing compatible candidate predictions are also considered.

Server outputs:

| Artifact | Path below `~/semeval_gpu_v3/` |
| --- | --- |
| Prediction ZIP | `outputs/h100_v5/submission_en_dev.zip` |
| Local score report | `models/h100_v5_512/reports/transformer_results.json` |
| Thresholds and selected model paths | `models/h100_v5_512/inference.json` |
| Reports archive | `training_reports.zip` |

## Predict without training

On a machine with the selected checkpoints and GPU dependencies, run from
the project directory. On UPES, run GPU inference inside a PBS allocation:

```bash
python -m framing.predict --model models/h100_v5_512/inference.json --articles data/english/dev-articles --target data/english/dev-target.tsv --output outputs/reproduced/subtask_1_best_prediction.txt --zip outputs/reproduced/submission_en_dev.zip
```

For a future English phase, supply that phase's participant file and raw
articles. Do not reuse this development ZIP for another language or target.
The saved metadata includes the model-specific title input, ensemble weights,
temperature and per-label thresholds.

To validate/package the already downloaded predictions locally:

```powershell
& .\.venv\Scripts\python.exe -m framing.package --predictions outputs/subtask_1_best_prediction.txt --target data/english/dev-target.tsv --output outputs/revalidated_en_dev.zip
```

This checks keys, order, labels and format. It does not calculate the hidden
competition score. The official result is recorded with its user-reported
provenance in `reports/final/official_scores.json`.
