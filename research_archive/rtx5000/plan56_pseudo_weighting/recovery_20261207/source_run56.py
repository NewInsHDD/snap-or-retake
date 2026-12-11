import os,json,subprocess,sys,traceback,time
from pathlib import Path
ROOT=Path(os.environ['EXPERIMENT_DIR'])
def state(stage,**fields):
    tmp=ROOT/'status.tmp';tmp.write_text(json.dumps(dict(stage=stage,wandb='disabled',updated_unix=time.time(),**fields),indent=2));tmp.replace(ROOT/'status.json')
def run(script,env,log):
    with log.open('w') as stream:subprocess.run([sys.executable,'-u',script],env=env,stdout=stream,stderr=subprocess.STDOUT,check=True)
def train(variant,fold):
    dest=ROOT/variant/f'fold{fold}'
    if (dest/'results.json').exists():return
    state('training',variant=variant,fold=fold)
    run('student56.py',{**os.environ,'EXPERIMENT_DIR':str(dest)},dest/f'logs/fold{fold}.log')
    from report56 import archive
    archive(ROOT)
try:
    if not (ROOT/'preflight.json').exists():
        state('preflight');run('preflight56.py',os.environ,ROOT/'preflight.log')
    for fold in [0,2]:
        for variant in ['weight02','weight05','weight10']:train(variant,fold)
    from report56 import decide,archive
    chosen=decide(ROOT)
    if chosen:
        for fold in [1,3]:
            for variant in ['weight02',chosen]:train(variant,fold)
    state('complete',extended_variant=chosen,confidence_variant='prepared_not_run')
    archive(ROOT)
except Exception:
    state('failed',error=traceback.format_exc())
    try:
        from report56 import archive
        archive(ROOT)
    except Exception:pass
    raise
