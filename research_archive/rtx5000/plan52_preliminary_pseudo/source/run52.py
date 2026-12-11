import os,json,subprocess,sys,traceback,zipfile
from pathlib import Path
ROOT=Path(os.environ['EXPERIMENT_DIR'])
def state(stage,**fields):
    p=ROOT/'status.tmp';p.write_text(json.dumps(dict(stage=stage,wandb='disabled',fold=2,**fields),indent=2));p.replace(ROOT/'status.json')
def run(script,env,log):
    with log.open('w') as stream:subprocess.run([sys.executable,'-u',script],env=env,stdout=stream,stderr=subprocess.STDOUT,check=True)
try:
    state('preflight')
    run('preflight52.py',os.environ,ROOT/'preflight.log')
    for variant in ['control','pseudo_weight02']:
        state('training',variant=variant)
        run('student52.py',{**os.environ,'EXPERIMENT_DIR':str(ROOT/variant)},ROOT/variant/'logs/fold2.log')
    state('reporting')
    from report52 import report
    result=report(ROOT)
    with zipfile.ZipFile(ROOT/'analysis.zip','w',zipfile.ZIP_DEFLATED) as z:
        for f in ROOT.rglob('*'):
            if f.is_file() and f.suffix in ('.csv','.py','.log','.json','.txt','.yaml','.yml') and '__pycache__' not in f.parts:z.write(f,f.relative_to(ROOT))
    state('complete',**{k:v for k,v in result.items() if k!='fold'})
except Exception:
    state('failed',error=traceback.format_exc());raise
