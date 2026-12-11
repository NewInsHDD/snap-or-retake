from pathlib import Path
import os,json,subprocess,sys,zipfile,traceback
ROOT=Path(os.environ['EXPERIMENT_DIR'])
def state(stage,**fields):
    p=ROOT/'status.tmp';p.write_text(json.dumps(dict(stage=stage,fold=0,wandb='disabled',**fields),indent=2));p.replace(ROOT/'status.json')
def run(args,env,log):
    with log.open('w') as stream:subprocess.run([sys.executable,'-u',*args],env=env,stdout=stream,stderr=subprocess.STDOUT,check=True)
try:
    state('preflight');run(['preflight54.py'],os.environ,ROOT/'logs/preflight.log')
    for name in ['half_pages','all_pages_matched_images']:
        assert not list((ROOT/name/'checkpoints').glob('*.pt'))
        state('training',arm=name)
        run(['train_reduced.py','--fold','0'],{**os.environ,'EXPERIMENT_DIR':str(ROOT/name)},ROOT/name/'logs/fold0.log')
        (ROOT/name/'status.json').write_text('{"stage":"complete","fold":0}')
    state('reporting')
    from report54 import report
    result=report(ROOT)
    with zipfile.ZipFile(ROOT/'analysis.zip','w',zipfile.ZIP_DEFLATED) as z:
        for f in ROOT.rglob('*'):
            if f.is_file() and f.suffix in ('.csv','.json','.yaml','.txt','.py','.log','.yml') and '__pycache__' not in f.parts:z.write(f,f.relative_to(ROOT))
    state('complete',**{k:v for k,v in result.items() if k!='fold'})
except Exception:
    state('failed',error=traceback.format_exc());raise
