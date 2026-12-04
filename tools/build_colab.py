"""Build the single standalone launcher used by the UPES H100 workflow."""
import base64
import io
from pathlib import Path
import zipfile


def main():
    root = Path(__file__).resolve().parents[1]
    paths = []
    for directory in ['framing', 'official', 'tests', 'data/english']:
        paths.extend(p for p in (root / directory).rglob('*')
                     if p.is_file() and '__pycache__' not in p.parts)
    paths.extend(root / name for name in [
        'requirements.txt', 'requirements-gpu.txt', 'tools/submit_upes_h100.pbs',
        'tools/colab_entry.py', 'README.md', 'GPU_RUN_GUIDE.md',
        'reports/data_audit.json', 'reports/parameter_review.json',
        'reports/tokenization_audit.json', 'reports/gpu_v3_data_audit.json',
    ] if (root / name).exists())
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, 'w', zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(paths):
            archive.write(path, path.relative_to(root).as_posix())
    encoded = base64.b64encode(buffer.getvalue()).decode()
    source = (root / 'tools/colab_entry.py').read_text(encoding='utf-8').replace(
        "'__ENGLISH_BUNDLE_BASE64__'", repr(encoded))
    compile(source, 'SemEval2027_Run_Once_Fixed.py', 'exec')
    destination = root / 'colab/SemEval2027_Run_Once_Fixed.py'
    destination.parent.mkdir(exist_ok=True)
    destination.write_text(source, encoding='utf-8')
    print(f'Built {destination} ({len(paths)} embedded files; {destination.stat().st_size:,} bytes)')


if __name__ == '__main__':
    main()
