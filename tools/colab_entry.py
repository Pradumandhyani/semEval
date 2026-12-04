"""Self-contained server/Colab GPU launcher; build_colab.py embeds the corpus."""
PROFILE = 'h100'  # Profile used for the submitted English ensemble.
MAX_LENGTH = 256  # Fallback for optional older profiles; H100 uses 512 below.
MAX_HOURS = 6.0  # Per-invocation training budget, excluding setup/final inference.
PROJECT_DIRECTORY = None  # Local default: ./semeval_gpu_v3
USE_GOOGLE_DRIVE = True  # Used only inside Google Colab.
DOWNLOAD_WEIGHTS = False
EMBEDDED_BUNDLE = '__ENGLISH_BUNDLE_BASE64__'

import argparse
import base64
import importlib.util
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import traceback
import zipfile


def run_logged(command, path, allowed_codes=(0,)):
    path=Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    environment=os.environ.copy()
    environment.update(PYTHONUNBUFFERED='1',USE_TF='0',USE_FLAX='0',TOKENIZERS_PARALLELISM='false')
    with path.open('a',encoding='utf-8') as log:
        process=subprocess.Popen(command,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,
                                 text=True,encoding='utf-8',errors='replace',bufsize=1,env=environment)
        try:
            for line in process.stdout:
                print(line,end='',flush=True)
                log.write(line)
                log.flush()
            code=process.wait()
        except BaseException:
            process.terminate()
            process.wait()
            raise
    if code not in allowed_codes:
        raise RuntimeError(f'Step failed (exit {code}). See {path.resolve()} for the actual error.')
    return code


def make_reports_archive(project, model_root, filename='training_reports.zip'):
    destination=project/filename
    with zipfile.ZipFile(destination,'w',zipfile.ZIP_DEFLATED) as archive:
        for root in [project/'reports',model_root]:
            for path in root.rglob('*'):
                if path.is_file() and path.suffix in {'.json','.csv','.log','.tsv','.svg'}:
                    archive.write(path,path.relative_to(project).as_posix())
    return destination


def main(argv=None):
    in_colab=importlib.util.find_spec('google.colab') is not None if importlib.util.find_spec('google') else False
    parser=argparse.ArgumentParser(description='Transfer this one file to your GPU server and run it with Python.')
    parser.add_argument('--project-dir',default=PROJECT_DIRECTORY)
    parser.add_argument('--profile',choices=['balanced','competition','research','quick','h100'],default=PROFILE)
    parser.add_argument('--max-length',type=int,default=None)
    parser.add_argument('--max-hours',type=float,default=MAX_HOURS)
    parser.add_argument('--batch-size',type=int)
    parser.add_argument('--checkpoint-steps',type=int,default=50)
    parser.add_argument('--no-refit',action='store_true')
    parser.add_argument('--skip-install',action='store_true')
    parser.add_argument('--review-selection',action='store_true',help='Review saved baseline/transformer validation probabilities on CPU without training or test evaluation')
    parser.add_argument('--reselect-only',action='store_true',help='Select and package existing models without further training; preserve original reports')
    mode=parser.add_mutually_exclusive_group()
    mode.add_argument('--prepare-only',action='store_true',help='Install CUDA dependencies and download model assets; no GPU or training required')
    mode.add_argument('--offline',action='store_true',help='Use installed packages and cached model files without network access')
    parser.add_argument('--no-drive',action='store_true')
    parser.add_argument('--torch-index-url',default='https://download.pytorch.org/whl/cu126')
    parser.add_argument('--reuse-root',action='append',default=[],help='Existing experiment root with recipes and checkpoints')
    args=parser.parse_args([] if argv is None and 'ipykernel' in sys.modules else argv)
    if args.max_length is None:
        args.max_length=512 if args.profile=='h100' else MAX_LENGTH
    if args.review_selection and args.reselect_only or args.prepare_only and (args.review_selection or args.reselect_only):
        parser.error('Choose a single preparation, validation review, or reselection workflow')
    # Resolve external checkpoints before changing the working directory.
    args.reuse_root=[str(Path(root).expanduser().resolve()) for root in args.reuse_root]
    if not 64<=args.max_length<=512 or args.max_hours<=0 or args.checkpoint_steps<1:
        parser.error('max-length must be 64..512; max-hours and checkpoint-steps must be positive')
    if args.batch_size is not None and args.batch_size not in [1,2,4,8,16]:
        parser.error('batch-size must be 1, 2, 4, 8, or 16')
    if args.project_dir:
        project=Path(args.project_dir).expanduser().resolve()
    elif in_colab and USE_GOOGLE_DRIVE and not args.no_drive:
        from google.colab import drive
        drive.mount('/content/drive')
        project=Path('/content/drive/MyDrive/SemEval2027_GPU_v3')
    else:
        project=(Path('/content') if in_colab else Path.cwd())/'semeval_gpu_v3'
    project.mkdir(parents=True,exist_ok=True)
    if EMBEDDED_BUNDLE.startswith('__'):
        raise RuntimeError('Run generated colab/SemEval2027_Run_Once_Fixed.py, not tools/colab_entry.py')
    with zipfile.ZipFile(io.BytesIO(base64.b64decode(EMBEDDED_BUNDLE))) as archive:
        for member in archive.infolist():
            if not (project/member.filename).resolve().is_relative_to(project.resolve()):
                raise ValueError('Invalid archive path')
        archive.extractall(project)
    os.chdir(project)
    # The login and compute nodes share this project folder. Set cache variables
    # before importing Hugging Face in any child process.
    cache=project/'hf_cache'
    os.environ.update(HF_HOME=str(cache),HF_HUB_CACHE=str(cache/'hub'),
                      HUGGINGFACE_HUB_CACHE=str(cache/'hub'),HF_HUB_DISABLE_TELEMETRY='1')
    os.environ.pop('TRANSFORMERS_CACHE',None)
    if args.offline:
        args.skip_install=True
        os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',HF_DATASETS_OFFLINE='1')
    elif args.prepare_only:
        os.environ.update(HF_HUB_OFFLINE='0',TRANSFORMERS_OFFLINE='0')
    h100=args.profile=='h100'
    original_model_root=project/f'models/{"h100_v5" if h100 else "gpu_v3"}_{args.max_length}'
    selection_name='h100_selection_v5' if h100 else 'selection_v4'
    model_root=project/f'models/{selection_name}_{args.max_length}' if args.reselect_only else original_model_root
    output_root=project/f'outputs/{selection_name}' if args.reselect_only else project/f'outputs/{"h100_v5" if h100 else "gpu_v3"}'
    report_dir=model_root/'reports'
    Path('reports').mkdir(exist_ok=True)
    print('Project and persistent checkpoints:',project,flush=True)
    print('Python:',sys.executable,'| profile:',args.profile,'| training hours:',args.max_hours,flush=True)
    dump=dict(profile=args.profile,max_length=args.max_length,max_hours=args.max_hours,
              project=str(project),launcher_version=5,prepare_only=args.prepare_only,offline=args.offline,
              review_selection=args.review_selection,reselect_only=args.reselect_only,
              hf_cache=str(cache))
    config_name='selection_review_config.json' if args.review_selection else ('reselection_config.json' if args.reselect_only else 'launch_config.json')
    (Path('reports')/config_name).write_text(json.dumps(dump,indent=2),encoding='utf-8')
    if args.review_selection:
        review_root=project/f'models/{"h100_review" if h100 else "selection_review"}_{args.max_length}'
        run_logged([sys.executable,'-m','framing.audit'],'reports/selection_review.log')
        command=[sys.executable,'-u','-m','framing.train_experiments','--optimize-only',
                 '--profile',args.profile,'--max-length',str(args.max_length),
                 '--out',str(review_root),'--reuse-root',str(original_model_root)]
        run_logged(command,
                   'reports/selection_review.log')
        print('VALIDATION_REVIEW_READY:',review_root/'reports/experiment_comparison.csv',flush=True)
        print('No training or held-out test evaluation was performed.',flush=True)
        return
    if args.reselect_only:
        args.skip_install=True
    if not args.skip_install:
        if args.prepare_only:
            # Login nodes have no working GPU. Install an explicit CUDA wheel
            # rather than choosing a CPU wheel from CUDA availability there.
            run_logged([sys.executable,'-m','pip','install','--upgrade','torch==2.6.0',
                        '--index-url',args.torch_index_url],'reports/setup.log')
        run_logged([sys.executable,'-m','pip','install','-q','-r','requirements-gpu.txt'],'reports/setup.log')
    if args.prepare_only or args.offline:
        if args.prepare_only:
            run_logged([sys.executable,'-m','framing.audit'],'reports/preparation.log')
        command=[sys.executable,'-u','-m','framing.prepare_models','--profile',args.profile,
                 '--max-length',str(args.max_length)]
        if args.offline:
            command+=['--offline']
        run_logged(command,'reports/preparation.log')
        if args.prepare_only:
            run_logged([sys.executable,'-m','pip','check'],'reports/preparation.log')
            print('PREPARATION_COMPLETE: dependencies and model files are ready; no GPU training was started.',flush=True)
            print('On the allocated GPU node, run the same launcher/project/profile with --offline.',flush=True)
            return
    probe=subprocess.run([sys.executable,'-c',
        'import torch; print(torch.__version__); raise SystemExit(0 if torch.cuda.is_available() else 1)'],
        capture_output=True,text=True)
    if probe.returncode and not args.skip_install and shutil.which('nvidia-smi'):
        print('Installing CUDA-enabled PyTorch for the NVIDIA GPU.',flush=True)
        run_logged([sys.executable,'-m','pip','install','--upgrade','torch>=2.6,<3',
                    '--index-url',args.torch_index_url],'reports/setup.log')
    run_logged([sys.executable,'-c',
        "import torch; assert torch.cuda.is_available(), 'CUDA is unavailable. Check NVIDIA driver and CUDA-enabled PyTorch: https://pytorch.org/get-started/locally/'; print('GPU:',torch.cuda.get_device_name(0))"],
        'reports/setup.log')
    run_logged([sys.executable,'-m','framing.audit'],'reports/setup.log')
    run_logged([sys.executable,'-m','unittest','discover','-s','tests','-v'],'reports/setup.log')
    if not args.reselect_only:
        run_logged([sys.executable,'-u','-m','framing.baseline','--out','models/baseline_v3',
                    '--report-dir','reports/baseline_v3','--reuse'],'reports/baseline.log')
        run_logged([sys.executable,'-m','framing.optimize_saved'],'reports/baseline.log')
    command=[sys.executable,'-u','-m','framing.train_experiments','--profile',args.profile,
             '--max-length',str(args.max_length),'--max-hours',str(args.max_hours),
             '--checkpoint-steps',str(args.checkpoint_steps),'--out',str(model_root),'--output-dir',str(output_root)]
    if args.batch_size:
        command+=['--batch-size',str(args.batch_size)]
    if args.no_refit:
        command+=['--no-refit']
    if args.reselect_only:
        command+=['--select-only','--reuse-root',str(original_model_root)]
    for root in args.reuse_root:
        command+=['--reuse-root',str(Path(root).expanduser().resolve())]
    try:
        log_name='reselection' if args.reselect_only else ('h100_training' if h100 else 'training')
        code=run_logged(command,f'reports/{log_name}.log',allowed_codes=(0,75))
    finally:
        reports_zip=make_reports_archive(project,model_root,'selection_reports.zip' if args.reselect_only else 'training_reports.zip')
        print('Report archive:',reports_zip,flush=True)
    if code==75:
        print('Training paused with a saved checkpoint. Rerun the same file and project directory to resume.',flush=True)
        return
    required=[output_root/'submission_en_dev.zip',report_dir/'transformer_results.json',
              report_dir/'final_submission.json',model_root/'inference.json']
    missing=[str(path) for path in required if not path.exists()]
    if missing:
        raise RuntimeError(f'Missing expected outputs: {missing}')
    scorer=[sys.executable,'official/scorer-subtask-1.py']
    run_logged(scorer+['-p',str(output_root/'subtask_1_best_prediction.txt'),'-f','data/english/labels.txt'],
               'reports/verification.log')
    run_logged(scorer+['-p',str(report_dir/'transformer_test_predictions.tsv'),
                      '-g',str(report_dir/'transformer_test_gold.tsv'),'-f','data/english/labels.txt'],
               'reports/verification.log')
    report=json.loads((report_dir/'transformer_results.json').read_text())
    scores=report['heldout_test']
    print('\nLOCAL ARTICLE-DISJOINT TEST RESULTS',flush=True)
    for key,label in [('micro_f1','Micro F1 (competition metric)'),('macro_f1','Macro F1'),
                      ('exact_match_accuracy','Exact-match accuracy')]:
        print(f'{label}: {scores[key]:.5f} ({scores[key]:.2%})',flush=True)
    print('Selected models:',', '.join(report['selected']['members']),flush=True)
    if report.get('test_status'):
        print(report['test_status'],flush=True)
    target=.70 if h100 else .50
    print(f'Micro F1 target: {target:.2f}. Only the measured scores above are results.',flush=True)
    with (report_dir/'metrics_summary.csv').open('w',encoding='utf-8') as f:
        f.write('metric,score\n')
        for key,value in scores.items():
            f.write(f'{key},{value}\n')
    reports_zip=make_reports_archive(project,model_root,'selection_reports.zip' if args.reselect_only else 'training_reports.zip')
    print('Prediction ZIP:',required[0],flush=True)
    print('Metrics:',report_dir/'transformer_results.json',flush=True)
    print('Checkpoint directory:',model_root,flush=True)
    if in_colab:
        from google.colab import files
        try:
            files.download(str(required[0]))
            files.download(str(reports_zip))
            if DOWNLOAD_WEIGHTS:
                with zipfile.ZipFile('trained_models.zip','w',zipfile.ZIP_STORED) as archive:
                    included=set()
                    for path in model_root.rglob('*'):
                        if path.is_file():
                            archive.write(path,path.relative_to(project))
                            included.add(path.resolve())
                    metadata=json.loads((model_root/'inference.json').read_text())
                    for name in metadata['models']:
                        model_path=(model_root/name).resolve() if metadata.get('paths_relative_to_metadata') else Path(name).resolve()
                        if not model_path.is_relative_to(project):
                            raise ValueError('A referenced model is outside the project; save it separately before moving the inference metadata')
                        paths=[model_path] if model_path.is_file() else model_path.rglob('*')
                        for path in paths:
                            if path.is_file() and path.resolve() not in included:
                                archive.write(path,path.relative_to(project))
                                included.add(path.resolve())
                files.download('trained_models.zip')
        except Exception as error:
            print('Automatic download failed:',error,'; retrieve the paths printed above.',flush=True)


if __name__=='__main__':
    try:
        main()
    except Exception:
        traceback.print_exc()
        print('RUN INCOMPLETE. Check reports/setup.log and reports/training.log in the project folder.',flush=True)
        raise
