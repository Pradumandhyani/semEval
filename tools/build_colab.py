"""Build a self-contained private Colab notebook from this EN-only project."""
import base64
import io
import json
from pathlib import Path
import zipfile


def main():
    root=Path(__file__).resolve().parents[1]
    paths=[]
    for directory in ['framing','official','tests','data/english']:
        paths.extend(p for p in (root/directory).rglob('*') if p.is_file() and '__pycache__' not in p.parts)
    paths.extend(root/name for name in ['requirements.txt','requirements-gpu.txt'])
    paths.extend(p for p in [root/'README.md',root/'reports/data_audit.json'] if p.exists())
    buffer=io.BytesIO()
    with zipfile.ZipFile(buffer,'w',zipfile.ZIP_DEFLATED) as archive:
        for path in paths:
            archive.write(path,path.relative_to(root).as_posix())
    (root/'colab').mkdir(exist_ok=True)
    (root/'colab/english_training_bundle.zip').write_bytes(buffer.getvalue())
    encoded=base64.b64encode(buffer.getvalue()).decode()
    def cell(kind,source):
        entry=dict(cell_type=kind,metadata={},source=source.splitlines(keepends=True))
        if kind=='code':
            entry.update(execution_count=None,outputs=[])
        return entry
    cells=[
        cell('markdown','# SemEval 2027 Task 9 — English Subtask 1\n\n'
             'Select **Runtime → Change runtime type → T4 GPU**, then **Runtime → Run all**. '
             'The English text training data and official dev target are embedded privately in this notebook. '
             'Three fresh supervised fine-tuning runs are compared using article-disjoint validation. '
             'Only the selected system is evaluated on the local test partition, then refitted on all training rows. '
             'The final ZIP targets the **English development phase**. No dev labels, images or non-English data are used.\n'),
        cell('code',"import torch\nassert torch.cuda.is_available(), 'Select a T4 GPU under Runtime > Change runtime type.'\nprint(torch.cuda.get_device_name(0))\n"),
        cell('code',"import base64, io, os, zipfile\nfrom pathlib import Path\nproject = Path('/content/semeval_english')\nproject.mkdir(exist_ok=True)\nbundle = '"+encoded+"'\nwith zipfile.ZipFile(io.BytesIO(base64.b64decode(bundle))) as z:\n    z.extractall(project)\nos.chdir(project)\nprint('English-only project unpacked:', project)\n"),
        cell('code',"import subprocess, sys\nsubprocess.check_call([sys.executable, '-m', 'pip', 'install', '-q', '-r', 'requirements-gpu.txt'])\nsubprocess.check_call([sys.executable, '-m', 'unittest', 'discover', '-s', 'tests', '-v'])\n"),
        cell('code',"# competition compares DeBERTa-v3 base twice and large once.\n# Use --profile quick for two smaller runs if your GPU quota is limited.\n# Re-running resumes completed runs from this session's saved checkpoints.\nimport subprocess, sys\nsubprocess.run([sys.executable, '-u', '-m', 'framing.train_gpu', '--profile', 'competition'], check=True)\n"),
        cell('code',"import json, subprocess, sys, zipfile\nfrom google.colab import files\nsubprocess.check_call([sys.executable, 'official/scorer-subtask-1.py', '-p', 'outputs/subtask_1_best_prediction.txt', '-f', 'data/english/labels.txt'])\nsubprocess.check_call([sys.executable, 'official/scorer-subtask-1.py', '-p', 'reports/transformer_test_predictions.tsv', '-g', 'reports/transformer_test_gold.tsv', '-f', 'data/english/labels.txt'])\nprint(Path('reports/transformer_results.json').read_text())\nfiles.download('outputs/submission_en_dev.zip')\nwith zipfile.ZipFile('training_reports.zip', 'w', zipfile.ZIP_DEFLATED) as z:\n    for p in Path('reports').rglob('*'):\n        if p.is_file(): z.write(p)\nfiles.download('training_reports.zip')\n"),
        cell('markdown','## Save trained weights before the Colab session expires\n\n'
             'The submission ZIP contains only predictions. The trained models are under `models/deberta/final/` '
             'and `models/deberta/inference.json`. Download `trained_models.zip` below to preserve them. '
             'This can be several GB. Colab storage is temporary; you can also copy models to your own mounted Drive.\n'),
        cell('code',"# Run this cell separately when ready to download several GB of trained weights.\n# import zipfile\n# from google.colab import files\n# with zipfile.ZipFile('trained_models.zip', 'w', zipfile.ZIP_STORED) as z:\n#     for p in Path('models/deberta/final').rglob('*'):\n#         if p.is_file(): z.write(p)\n#     z.write('models/deberta/inference.json')\n# files.download('trained_models.zip')\n"),
    ]
    notebook=dict(nbformat=4,nbformat_minor=5,metadata=dict(
        accelerator='GPU',colab=dict(name='SemEval2027_English.ipynb',provenance=[]),
        kernelspec=dict(name='python3',display_name='Python 3'),language_info=dict(name='python')),cells=cells)
    path=root/'colab/SemEval2027_English.ipynb'
    path.write_text(json.dumps(notebook,ensure_ascii=False,indent=1),encoding='utf-8')
    print(f'Built {path} ({path.stat().st_size:,} bytes)')


if __name__=='__main__':
    main()
