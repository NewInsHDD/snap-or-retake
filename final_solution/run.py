"""Offline final-solution launcher. Requires only Python's standard library on the host."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for part in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(part)
    return h.hexdigest()


def verify(weights):
    records = json.loads((ROOT / 'final_solution/checkpoints.json').read_text())
    results = []
    for row in records['files']:
        p = weights / row['path']
        if not p.is_file():
            raise FileNotFoundError(f'Missing original checkpoint: {p}')
        if p.stat().st_size != row['bytes'] or digest(p) != row['sha256']:
            raise ValueError(f'Checkpoint size/SHA-256 mismatch: {p}')
        results.append(row['path'])
    return results


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('command', choices=['verify', 'predict', 'smoke', 'prepare-training', 'train'])
    p.add_argument('--raw', type=Path, required=True)
    p.add_argument('--weights', type=Path, required=True)
    p.add_argument('--work', type=Path, required=True)
    p.add_argument('--model', choices=['mobile', 'convnext1536', 'convnext1024', 'dino'])
    p.add_argument('--fold', type=int, choices=range(4), default=0)
    p.add_argument('--limit', type=int, help='Diagnostic prediction subset; omit for all test images')
    p.add_argument('--regression-image', default='snap-final-regression:1')
    p.add_argument('--sam-image', default='snap-final-sam2:1')
    p.add_argument('--gpu', default='0')
    p.add_argument('--driver-host-root', type=Path, help='Optional Docker-snap host root for explicit read-only NVIDIA driver mounts')
    a = p.parse_args()
    a.raw, a.weights, a.work = a.raw.resolve(), a.weights.resolve(), a.work.resolve()
    if not (a.raw / 'sample_submission.csv').is_file():
        p.error('--raw must contain sample_submission.csv and test/*.jpg')
    if a.limit is not None and a.limit < 1:
        p.error('--limit must be positive')
    if a.command == 'train' and (not a.model or a.limit):
        p.error('train needs --model, and does not allow --limit')
    a.work.mkdir(parents=True, exist_ok=True)
    verified = verify(a.weights)
    (a.work / 'verified_checkpoints.json').write_text(json.dumps(verified, indent=2))
    if a.command == 'verify':
        print(f'Verified {len(verified)} original checkpoint files.')
        return
    images={}
    for image in [a.regression_image,a.sam_image]:
        images[image]=subprocess.check_output(['docker','image','inspect','--format','{{.Id}}',image],text=True).strip()
    # A work tree cannot silently change raw inputs, checkpoint identity, source or selection.
    fingerprint = dict(raw=str(a.raw), weights=str(a.weights), limit=a.limit, images=images,
                       checkpoint_manifest=digest(ROOT / 'final_solution/checkpoints.json'),
                       sources={str(q.relative_to(ROOT)): digest(q) for q in sorted((ROOT / 'final_solution').rglob('*'))
                                if q.is_file() and q.suffix in ('.py', '.json', '.yaml') and '__pycache__' not in q.parts})
    record = a.work / 'run_identity.json'
    if record.exists() and json.loads(record.read_text()) != fingerprint:
        raise ValueError('Work directory belongs to different inputs/source/settings; use a fresh --work.')
    record.write_text(json.dumps(fingerprint, indent=2))

    def job(mode, model=None):
        image = a.sam_image if mode in ('rectify', 'rectify-training', 'rectify-smoke') else a.regression_image
        cmd = ['docker', 'run', '--rm', '--pull=never', '--network', 'none', '--shm-size', '8g', '--read-only', '--tmpfs', '/tmp:rw,size=2g']
        if a.driver_host_root:
            cmd += ['--runtime=runc', '--device=/dev/nvidia'+a.gpu, '--device=/dev/nvidiactl', '--device=/dev/nvidia-uvm']
            for name in ['libcuda.so.1','libnvidia-ptxjitcompiler.so.1','libnvidia-nvvm.so.4']:
                cmd += ['-v', f'{a.driver_host_root}/usr/lib/x86_64-linux-gnu/{name}:/usr/local/nvidia/lib64/{name}:ro']
            cmd += ['-e','LD_LIBRARY_PATH=/usr/local/nvidia/lib64:/opt/conda/lib']
        else:
            cmd += ['--gpus',f'device={a.gpu}']
        if hasattr(os, 'getuid'):
            cmd += ['--user', f'{os.getuid()}:{os.getgid()}']
        for host, guest, access in [(ROOT, '/repo', 'ro'), (a.raw, '/raw', 'ro'),
                                    (a.weights, '/weights', 'ro'), (a.work, '/work', 'rw')]:
            cmd += ['-v', f'{host}:{guest}:{access}']
        for key, value in {'PYTHONDONTWRITEBYTECODE':'1', 'PYTHONUNBUFFERED':'1', 'OMP_NUM_THREADS':'4',
                           'XFORMERS_DISABLED':'1', 'WANDB_MODE':'disabled', 'WANDB_DISABLED':'true',
                           'TORCH_HOME':'/weights/pretrained', 'HF_HUB_OFFLINE':'1',
                           'MPLCONFIGDIR':'/tmp/matplotlib', 'HOME':'/tmp'}.items():
            cmd += ['-e', f'{key}={value}']
        cmd += [image, 'python', '-u', '/repo/final_solution/worker.py', mode, '--fold', str(a.fold)]
        if model:
            cmd += ['--model', model]
        if a.limit:
            cmd += ['--limit', str(a.limit)]
        print('Starting', mode, model or '', flush=True)
        subprocess.run(cmd, check=True)

    if a.command in ('predict', 'smoke'):
        job('rectify')
        for model in ['mobile', 'convnext1536', 'convnext1024', 'dino']:
            job('predict', model)
        job('blend')
        if a.command == 'smoke':
            job('rectify-smoke')
            for model in ['mobile', 'convnext1536', 'convnext1024', 'dino']:
                job('train-smoke', model)
    elif a.command == 'prepare-training':
        job('rectify-training')
        for model in ['mobile', 'convnext1536', 'convnext1024']:
            job('prepare-cnn', model)
    elif a.command == 'train':
        job('train', a.model)


if __name__ == '__main__':
    main()
