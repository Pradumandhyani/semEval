"""Template for a self-contained, one-cell Colab runner."""
# Poora cell ek saath run karo. Alag data folders upload nahi chahiye.
PROFILE = 'competition'  # 'balanced': two base models; 'quick': two small models
MAX_LENGTH = 256
PROJECT_DIRECTORY = '/content/semeval_english_v2'
DOWNLOAD_WEIGHTS = False  # True downloads several GB after success.
EMBEDDED_BUNDLE = '__ENGLISH_BUNDLE_BASE64__'

import base64
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import traceback
import zipfile


def run_logged(command, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a', encoding='utf-8') as log:
        process = subprocess.Popen(command, stdout=subprocess.PIPE,
                                   stderr=subprocess.STDOUT, text=True, bufsize=1)
        try:
            for line in process.stdout:
                print(line, end='', flush=True)
                log.write(line)
                log.flush()
            code = process.wait()
        except BaseException:
            process.terminate()
            process.wait()
            raise
    if code:
        raise RuntimeError(f'Step failed (exit {code}). Actual error upar aur {path} mein hai. '
                           'Training successful hone tak scoring/ZIP step nahi chalega.')


def main():
    if PROFILE not in {'balanced', 'competition', 'quick'}:
        raise ValueError('PROFILE must be balanced, competition, or quick')
    project = Path(PROJECT_DIRECTORY).resolve()
    project.mkdir(parents=True, exist_ok=True)
    if EMBEDDED_BUNDLE.startswith('__'):
        raise RuntimeError('Use generated colab/SemEval2027_Run_Once.py or notebook, not this template.')
    with zipfile.ZipFile(io.BytesIO(base64.b64decode(EMBEDDED_BUNDLE))) as archive:
        for member in archive.infolist():
            if not (project / member.filename).resolve().is_relative_to(project):
                raise ValueError('Invalid archive path')
        archive.extractall(project)
    os.chdir(project)
    print('English-only project:', project, flush=True)
    print('Profile:', PROFILE, '| token limit:', MAX_LENGTH, flush=True)
    print('Training cloud GPU par chalegi; laptop par model training nahi hogi.', flush=True)
    Path('reports').mkdir(exist_ok=True)
    Path('reports/launch_config.json').write_text(json.dumps(
        dict(profile=PROFILE, max_length=MAX_LENGTH, project=str(project), notebook_version=2),
        indent=2), encoding='utf-8')
    run_logged([sys.executable, '-c',
                "import torch; assert torch.cuda.is_available(), 'Runtime > Change runtime type > T4 GPU select karo'; print('GPU:', torch.cuda.get_device_name(0))"],
               'reports/setup.log')
    run_logged([sys.executable, '-m', 'pip', 'install', '-q', '-r', 'requirements-gpu.txt'],
               'reports/setup.log')
    run_logged([sys.executable, '-m', 'unittest', 'discover', '-s', 'tests', '-v'],
               'reports/setup.log')
    run_logged([sys.executable, '-u', '-m', 'framing.train_gpu', '--profile', PROFILE,
                '--max-length', str(MAX_LENGTH), '--out', f'models/deberta_v2_{MAX_LENGTH}'],
               'reports/training.log')
    required = [Path(name) for name in [
        'outputs/submission_en_dev.zip', 'outputs/subtask_1_best_prediction.txt',
        'reports/final_submission.json', 'reports/transformer_results.json',
        'reports/transformer_test_predictions.tsv', 'reports/transformer_test_gold.tsv',
    ]]
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        raise RuntimeError(f'Training did not produce expected outputs: {missing}')
    scorer = [sys.executable, 'official/scorer-subtask-1.py']
    run_logged(scorer + ['-p', 'outputs/subtask_1_best_prediction.txt',
                        '-f', 'data/english/labels.txt'], 'reports/verification.log')
    run_logged(scorer + ['-p', 'reports/transformer_test_predictions.tsv',
                        '-g', 'reports/transformer_test_gold.tsv',
                        '-f', 'data/english/labels.txt'], 'reports/verification.log')
    report = json.loads(Path('reports/transformer_results.json').read_text())
    scores = report['heldout_test']
    print('\nLOCAL ARTICLE-DISJOINT TEST RESULTS', flush=True)
    for key, label in [('micro_f1', 'Micro F1 (official primary metric)'),
                       ('macro_f1', 'Macro F1'), ('exact_match_accuracy', 'Exact-match accuracy')]:
        print(f'{label}: {scores[key]:.5f} ({scores[key]:.2%})', flush=True)
    print('Selected models:', ', '.join(report['selected']['members']), flush=True)
    if scores['micro_f1'] < 0.5:
        print('0.50 local Micro F1 target abhi achieve nahi hua. Is score ko 0.50+ claim mat karo.', flush=True)
    print('Hidden development Micro F1 sirf Codabench submission ke baad milega.', flush=True)
    with Path('reports/metrics_summary.csv').open('w', encoding='utf-8', newline='\n') as f:
        f.write('metric,score\n')
        for key, value in scores.items():
            f.write(f'{key},{value}\n')
    with zipfile.ZipFile('training_reports.zip', 'w', zipfile.ZIP_DEFLATED) as archive:
        for path in Path('reports').rglob('*'):
            if path.is_file():
                archive.write(path)
    print('\nSUCCESS: outputs/submission_en_dev.zip', flush=True)
    print('English Subtask 1 DEVELOPMENT phase mein sirf prediction ZIP submit karo.', flush=True)
    try:
        from google.colab import files
        files.download('outputs/submission_en_dev.zip')
        files.download('training_reports.zip')
        if DOWNLOAD_WEIGHTS:
            metadata_path = Path(f'models/deberta_v2_{MAX_LENGTH}/inference.json')
            metadata = json.loads(metadata_path.read_text())
            with zipfile.ZipFile('trained_models.zip', 'w', zipfile.ZIP_STORED) as archive:
                archive.write(metadata_path)
                for directory in metadata['models']:
                    for path in Path(directory).rglob('*'):
                        if path.is_file():
                            archive.write(path)
            files.download('trained_models.zip')
    except ImportError:
        print('Files are available in', project, flush=True)
    except Exception as error:
        print('Automatic download failed:', error, flush=True)
        print('Colab Files panel se outputs/submission_en_dev.zip aur training_reports.zip download karo.', flush=True)


if __name__ == '__main__':
    try:
        main()
    except Exception:
        traceback.print_exc()
        print('\nRUN INCOMPLETE: success ya 0.50+ score assume mat karo. '
              'Upar ka error aur reports/training.log share karo.', flush=True)
        raise
