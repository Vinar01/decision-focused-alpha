from __future__ import annotations
import argparse
import json
from dfalpha.utils import ROOT

def main():
    p=argparse.ArgumentParser()
    p.add_argument("stage",choices=["prepare","train","evaluate","report","all"])
    p.add_argument("--config",default="configs/study.json")
    p.add_argument("--evaluation-dir",default="evaluation_corrected")
    a=p.parse_args();cfg=json.loads((ROOT/a.config).read_text())
    from dfalpha.experiments import prepare,train,evaluate
    if a.stage in ("prepare","all"):print(prepare(cfg))
    if a.stage in ("train","all"):print(train(cfg))
    if a.stage in ("evaluate","all"):print(evaluate(cfg,a.evaluation_dir))
    if a.stage in ("report","all"):
        from dfalpha.reporting import report
        print(report(cfg,a.evaluation_dir))

if __name__=="__main__":main()
