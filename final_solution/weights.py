"""Explicit checkpoint extraction and optional online pretrained-initializer download."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import tarfile
import urllib.request

BASE=Path(__file__).resolve().parent


def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for data in iter(lambda:f.read(8388608),b''):h.update(data)
    return h.hexdigest()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('command',choices=['extract','download-initialization'])
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--archive',type=Path)
    a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    m=json.loads((BASE/'checkpoints.json').read_text())
    if a.command=='extract':
        if not a.archive:p.error('extract needs --archive')
        if sha(a.archive)!=m['archive_sha256']:raise ValueError('Archive SHA-256 mismatch')
        with tarfile.open(a.archive) as t:
            allowed={r['path']:r for r in m['files']}
            if {r.name for r in t.getmembers()}!=set(allowed):raise ValueError('Unexpected archive members')
            for name,row in allowed.items():
                member=t.getmember(name)
                if not member.isfile() or member.size!=row['bytes']:raise ValueError(name)
                dest=a.out/name;dest.parent.mkdir(parents=True,exist_ok=True)
                if not dest.exists():
                    with t.extractfile(member) as src,dest.open('xb') as dst:shutil.copyfileobj(src,dst)
                if sha(dest)!=row['sha256']:raise ValueError(f'Checkpoint mismatch: {dest}')
    else:
        for row in m['initialization_files']:
            dest=a.out/row['path'];dest.parent.mkdir(parents=True,exist_ok=True)
            if not dest.exists():
                part=dest.with_suffix(dest.suffix+'.part')
                with urllib.request.urlopen(row['url']) as src,part.open('wb') as dst:shutil.copyfileobj(src,dst)
                if sha(part)!=row['sha256']:raise ValueError(f'Initializer mismatch: {dest}')
                part.rename(dest)
            if sha(dest)!=row['sha256']:raise ValueError(f'Initializer mismatch: {dest}')
    print('Verified',a.command,'in',a.out)


if __name__=='__main__':main()
