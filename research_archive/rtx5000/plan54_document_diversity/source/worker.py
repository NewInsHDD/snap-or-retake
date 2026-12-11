"""Run one experiment, from preflight through the validated analysis files."""
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback
import yaml

root=Path(os.environ["EXPERIMENT_DIR"])
cfg=yaml.safe_load((root/"config.yaml").read_text())
source=root/"source"
def state(stage,**fields):
    p=root/"worker_status.tmp"
    p.write_text(json.dumps({"experiment":root.name,"stage":stage,"wandb":"disabled",**fields},indent=2))
    p.replace(root/"status.json")
def command(args,filename):
    with (root/"logs"/filename).open("w",buffering=1) as stream:
        subprocess.run([sys.executable,"-u",*args],cwd=source,stdout=stream,stderr=subprocess.STDOUT,check=True)
try:
    start=time.monotonic()
    assert os.environ["WANDB_MODE"]=="disabled"
    assert not list((root/"checkpoints").glob("*.pt")), "Existing training outputs"
    state("preflight")
    variant=cfg["experiment_number"]
    if variant==28:
        from hybrid import run
        run()
    else:
        if variant==38:
            from src.model import build_model
            from src.optim import param_groups
            model=build_model(cfg)
            groups=param_groups(model,.01,.0003)
            assert {g["lr"] for g in groups}=={.0003}
            assert {g["weight_decay"] for g in groups}=={0,.01}
            import torch
            assert all(param.requires_grad for param in model.encoder.parameters())
            model.train()
            model(torch.rand(1,1,128,128)).sum().backward()
            grad=model.encoder['features'][0][0].weight.grad
            assert grad is not None and torch.isfinite(grad).all() and grad.abs().sum()>0
            print("Full encoder trainable; stem gradient norm",grad.norm().item(),flush=True)
            del model,groups,grad
        elif variant==30:
            command(["preflight.py"],"preflight.log")
            command(["stem_equivalence_check.py"],"stem_check.log")
        else:
            raise ValueError(variant)
        for fold in range(4):
            state("training",fold=fold)
            command(["train_fold.py","--fold",str(fold)],f"fold{fold}.log")
    state("reporting")
    from analysis_report import report
    result=report()
    command(["scripts/check_submission.py",str(root/"predictions/submission.csv"),"--sample",
             str(Path(cfg["data"]["raw"])/"sample_submission.csv")],"check_submission.log")
    result["submission_check"]="passed"
    result["total_run_seconds"]=time.monotonic()-start
    (root/"results.json").write_text(json.dumps(result,indent=2)+"\n")
    state("complete",oof_rmse=result["eval_ok_oof"]["rmse"],total_run_seconds=result["total_run_seconds"])
    print(json.dumps(result,indent=2),flush=True)
except BaseException:
    state("failed",error=traceback.format_exc())
    raise

