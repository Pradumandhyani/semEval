"""Verify the downloaded archives contain every extracted file before cleanup."""
from pathlib import Path
import zlib
import zipfile
from framing.common import dump_json


def main():
    root=Path.cwd().resolve()
    names=['data-fourth-batch-russian-2026_11_1','starter-kit-v2','trialdataSemEval2027Task9 (1)']
    results=[]
    for name in names:
        directory=(root/name).resolve()
        archive=(root/(name+'.zip')).resolve()
        if directory.parent!=root or archive.parent!=root:
            raise ValueError('Unsafe source path')
        with zipfile.ZipFile(archive) as z:
            if z.testzip() is not None:
                raise ValueError(f'Corrupt ZIP: {archive}')
            entries={i.filename:i for i in z.infolist() if not i.is_dir()}
            files=[p for p in directory.rglob('*') if p.is_file()]
            mismatches=[]
            for path in files:
                relative=path.relative_to(directory).as_posix()
                info=entries.get(relative)
                if info is None:
                    mismatches.append(relative)
                    continue
                data=path.read_bytes()
                if len(data)!=info.file_size or zlib.crc32(data)&0xffffffff!=info.CRC:
                    mismatches.append(relative)
            results.append(dict(directory=str(directory),archive=str(archive),files=len(files),
                                mismatch_count=len(mismatches),mismatches=mismatches))
    dump_json('reports/archive_verification.json',results)
    print(results)
    if any(r['mismatch_count'] for r in results):
        raise ValueError('Extracted files differ: preserve them')


if __name__=='__main__':
    main()
