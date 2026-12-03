"""Create a self-contained one-cell Colab notebook and .py runner."""
import base64
import io
import json
from pathlib import Path
import zipfile


def main():
    root = Path(__file__).resolve().parents[1]
    paths = []
    for directory in ['framing', 'official', 'tests', 'data/english']:
        paths.extend(p for p in (root/directory).rglob('*')
                     if p.is_file() and '__pycache__' not in p.parts)
    paths.extend(root/name for name in ['requirements.txt', 'requirements-gpu.txt'])
    paths.extend(p for p in [root/'README.md', root/'reports/data_audit.json'] if p.exists())
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, 'w', zipfile.ZIP_DEFLATED) as archive:
        for path in paths:
            archive.write(path, path.relative_to(root).as_posix())
    destination = root/'colab'
    destination.mkdir(exist_ok=True)
    (destination/'english_training_bundle.zip').write_bytes(buffer.getvalue())
    encoded = base64.b64encode(buffer.getvalue()).decode()
    source = (root/'tools/colab_entry.py').read_text(encoding='utf-8').replace(
        "'__ENGLISH_BUNDLE_BASE64__'", repr(encoded))
    compile(source, 'SemEval2027_Run_Once.py', 'exec')
    (destination/'SemEval2027_Run_Once.py').write_text(source, encoding='utf-8')
    # Distinct filename helps users replace an already-downloaded broken copy.
    (destination/'SemEval2027_Run_Once_Fixed.py').write_text(source, encoding='utf-8')
    introduction = (
        '# SemEval 2027 Task 9 — English text framing\n\n'
        '**Sirf neeche ka ek code cell run karo. Koi extra folder upload nahi karna hai.**\n\n'
        '1. Colab ke **File > Open notebook > Upload** se is `.ipynb` ko open karo.\n'
        '2. **Runtime > Change runtime type > T4 GPU** select karo.\n'
        '3. Neeche wale **ek code cell** ka play button dabao aur training complete hone do.\n\n'
        'Configuration, English data, dependencies, training, scoring aur ZIP creation sab isi cell mein hain. '
        '`PROFILE` kisi doosre cell par depend nahi karta. Training fail hui toh scoring/download steps nahi chalenge.\n\n'
        '**Competition profile:** two DeBERTa-base runs and one DeBERTa-large run, '
        'mini-batches of 2/2/1, gradient accumulation, mixed precision, frozen vocabulary embeddings, '
        'and epoch checkpoints. `PROFILE = "balanced"` selects the two base models; '
        '`"quick"` selects two smaller models. Maximum sequence length defaults to 256. '
        'Training plus full-data refits may take several hours on a free T4. '
        'Compute availability and scores are not guaranteed.\n\n'
        'After success, download **submission_en_dev.zip** for **Subtask 1, English, development phase** '
        'and **training_reports.zip** for local Micro F1, Macro F1, exact-match accuracy and logs. '
        'Local scores are different from hidden Codabench scores. No hidden development annotations are used.\n\n'
        'If interrupted, rerun this cell in the same session: completed runs and saved epoch state are reused. '
        'Session expiration removes temporary storage; save checkpoints to your own persistent storage if needed. '
        'Model weights stay in `/content/semeval_english_v2/models/`. Set `DOWNLOAD_WEIGHTS = True` '
        'before running for a several-GB weights ZIP. Keep this notebook private: it embeds the corpus.\n'
    )
    notebook = dict(nbformat=4, nbformat_minor=5, metadata=dict(
        accelerator='GPU', colab=dict(name='SemEval2027_Run_Once.ipynb', provenance=[]),
        kernelspec=dict(name='python3', display_name='Python 3'), language_info=dict(name='python')),
        cells=[
            dict(cell_type='markdown', id='instructions-v2', metadata={}, source=introduction.splitlines(keepends=True)),
            dict(cell_type='code', id='run-everything-v2', metadata={}, execution_count=None,
                 outputs=[], source=source.splitlines(keepends=True)),
        ])
    for filename in ['SemEval2027_Run_Once.ipynb', 'SemEval2027_English.ipynb']:
        path = destination/filename
        path.write_text(json.dumps(notebook, ensure_ascii=False, indent=1), encoding='utf-8')
        print(f'Built {path} ({path.stat().st_size:,} bytes)')


if __name__ == '__main__':
    main()
