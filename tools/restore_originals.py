"""Recover verified original packages into their original workspace directories."""
from pathlib import Path
import zipfile

root=Path.cwd().resolve()
for name in ['data-fourth-batch-russian-2026_11_1','starter-kit-v2','trialdataSemEval2027Task9 (1)']:
    source=root/'_original_archives'/(name+'.zip')
    destination=root/name
    destination.mkdir(exist_ok=True)
    with zipfile.ZipFile(source) as z:
        for info in z.infolist():
            target=(destination/info.filename).resolve()
            if not target.is_relative_to(destination.resolve()):
                raise ValueError('Unsafe archive member')
        z.extractall(destination)
    print('Restored',destination)
