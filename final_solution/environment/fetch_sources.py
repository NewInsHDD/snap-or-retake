"""Build-time-only retrieval of fixed, verified upstream source archives."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import tarfile
import tempfile
import urllib.request


def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for data in iter(lambda:f.read(8388608),b''):h.update(data)
    return h.hexdigest()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('name',choices=['sam2','dinov2'])
    p.add_argument('--root',type=Path,required=True)
    a=p.parse_args()
    manifest=json.loads((Path(__file__).parent/'dependencies.json').read_text())
    spec=manifest[a.name]
    if a.root.exists():raise ValueError(f'Refusing to overwrite {a.root}')
    with tempfile.TemporaryDirectory(prefix='verified-upstream-') as tmp:
        tmp=Path(tmp);archive=tmp/'source.tar.gz'
        with urllib.request.urlopen(spec['archive_url'],timeout=60) as src,archive.open('wb') as dst:
            shutil.copyfileobj(src,dst)
        if sha(archive)!=spec['archive_sha256']:raise ValueError('Upstream archive SHA-256 mismatch')
        extracted=tmp/'extracted';extracted.mkdir()
        with tarfile.open(archive) as t:
            for m in t.getmembers():
                path=Path(m.name)
                if path.is_absolute() or '..' in path.parts:raise ValueError('Unsafe archive member')
            t.extractall(extracted,filter='data')
        roots=list(extracted.iterdir())
        if len(roots)!=1 or not roots[0].is_dir():raise ValueError('Unexpected archive layout')
        for relative,digest in spec['verified_files'].items():
            if sha(roots[0]/relative)!=digest:raise ValueError(f'Tested upstream source differs: {relative}')
        shutil.copytree(roots[0],a.root)
        for path in [a.root,*a.root.rglob('*')]:
            if not path.is_symlink():path.chmod(path.stat().st_mode | 0o444 | (0o111 if path.is_dir() else 0))
        (a.root/'VERIFIED_SOURCE.json').write_text(json.dumps({k:v for k,v in spec.items() if k!='verified_files'},indent=2))
    print(f'Verified {a.name} at {spec["commit"]}; {len(spec["verified_files"])} tested files match.')


if __name__=='__main__':main()
