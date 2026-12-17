"""DGRNA transfer of locked RiNALMo decoder settings without fitting."""
import argparse
import json
from pathlib import Path
import sys

from pk_audit import atomic,metrics,rows
from pk_select import summarize
from pk_weight import intervals

ANALYSIS="analysis/pk_dgrna_locked_v1"


def evaluate(root):
    import numpy as np
    import torch
    from pk_transfer import dgrna_runtime
    dgrna_runtime()
    import train_broader as trial
    from pk_prune import prune_pairs
    from pk_rescue import rescue_pairs
    from pk_weight import window_probabilities

    C,B,P=trial.C,trial.B,trial.P
    out=root/ANALYSIS
    out.mkdir(parents=True,exist_ok=True)
    checkpoint=root/"runs/blanca/conditions/DGRNA/output_after_training/epoch_3.pt"
    source=checkpoint.parent
    summary=C.read(source/"summary.json")
    assert summary["status"]=="COMPLETE" and summary["best_epoch"]==3
    digest=C.sha(checkpoint)
    assert digest==summary["best_checkpoint_sha256"]
    gate=C.read(trial.HERE/"training_inputs.json")
    saved=torch.load(checkpoint,map_location="cpu",weights_only=False)
    cond=saved["condition"]
    assert cond["family"]=="DGRNA" and cond["head_physics"] and cond["prediction_direct_physics"]
    torch.set_num_threads(4)
    torch.backends.cudnn.deterministic=True
    torch.backends.cudnn.benchmark=False
    torch.backends.cuda.matmul.allow_tf32=True
    predictor=P.Predictor("DGRNA",True)
    head,early,late=predictor.build_heads(True,"binary")
    weights={k:p for k,p in predictor.backbone.named_parameters() if "lora_" in k}
    assert weights.keys()==saved["lora_state_dict"].keys()
    with torch.no_grad():
        for key,param in weights.items():
            param.copy_(saved["lora_state_dict"][key])
    for m,key in ((head,"head_state_dict"),(early,"early_state_dict"),(late,"late_state_dict")):
        m.load_state_dict(saved[key],strict=True)
        m.eval()

    for folder in ("pk_fresh_3d_v1","pk_long_filter_blind_v1"):
        original=root/"analysis"/folder
        panel=original/"screened.jsonl.gz"
        feature=C.read(original/"features.json")
        screen=C.read(original/"screen.json")
        assert feature["status"]=="PASS" and feature["panel_sha256"]==C.sha(panel)==screen["panel_sha256"]
        assert feature["engine_sha256"]==C.sha(root/"cache/engine.json")==gate["feature_engine_sha256"]
        destination=out/folder
        destination.mkdir(exist_ok=True)
        data=list(rows(panel))
        assert len(data)==screen["accepted"]
        manifest=dict(ids=[r["id"] for r in data],panel_sha256=C.sha(panel),checkpoint_sha=digest,
                      rule={"prune":.9,"rescue_weight":.25,"stem_length":3},fitted=False,
                      code_sha256=C.sha(Path(__file__)))
        path=destination/"manifest.json"
        if path.exists(): assert C.read(path)==manifest
        else: atomic(path,manifest)
        records=[]
        with torch.inference_mode():
            for j,row in enumerate(data):
                rid=row["id"]
                file=destination/("%04d.json"%j)
                if file.exists():
                    r=C.read(file);assert r["id"]==rid;records.append(r);continue
                p=original/"features/inputs"/rid[4:6]/(rid+".npz")
                assert C.sha(p)==feature["entries"][rid]
                raw,valid,prior=trial.arm.load_example(row,original/"features")
                signal,valid=P.encode_signal(raw[:,0],valid,"binary")
                length=len(row["sequence"])
                coverage=np.zeros(prior.shape,np.uint8)
                logits=[]
                for a,b in B.windows(length):
                    physics=torch.as_tensor(prior[a:b,a:b],device="cuda",dtype=torch.float32)
                    score=predictor.forward(row["sequence"][a:b],signal[a:b],valid[a:b],physics,head,early,late)
                    logits.append(((a,b),score,physics))
                    coverage[a:b,a:b]+=1
                full,low=[window_probabilities(B,logits,prior,coverage,w) for w in (1.,.25)]
                observed=np.array([x=="1" for x in row["score_mask"]])
                for matrix in (full,low):
                    matrix[~observed,:]=0.
                    matrix[:,~observed]=0.
                baseline=trial.fresh.DECODER.decode(full,method="greedy")
                rescue=rescue_pairs(prune_pairs(baseline,full,.9),trial.fresh.DECODER.decode(low,method="greedy"),3)
                gold={(i,j) for i,j in row["pairs"] if observed[i] and observed[j]}
                assert len(gold)==row["scored_pair_count"]
                ge=trial.fresh.DECODER.crossing_events(gold)
                r=dict(id=rid,group=row["split_group"],tier=row["tier"],pk=bool(ge),paired=bool(gold),
                       scores=[metrics(x,gold,ge,trial.fresh.DECODER.crossing_events) for x in (baseline,rescue)],
                       predictions=[sorted(x) for x in (baseline,rescue)])
                atomic(file,r)
                records.append(r)
                print(folder,j+1,len(data),flush=True)
        atomic(destination/"per_rna.json",records)
        atomic(destination/"complete.json",dict(rows=len(records),checkpoint_sha=digest))


def report(root):
    out=root/ANALYSIS
    results={}
    text=["# DGRNA — locked prune/rescue transfer","",
          "Both decoders use the same DGRNA epoch-3 checkpoint, binary neural RNet SHAPE, "
          "and unchanged numeric RNet-guided RNAstructure probabilities. RiNALMo's decoder settings "
          "were applied without calibration. These panels were previously inspected.",""]
    for folder in ("pk_fresh_3d_v1","pk_long_filter_blind_v1"):
        source=out/folder
        data=json.loads((source/"per_rna.json").read_text())
        receipt=json.loads((source/"complete.json").read_text())
        manifest=json.loads((source/"manifest.json").read_text())
        assert receipt["rows"]==len(data) and [r["id"] for r in data]==manifest["ids"]
        paired=[r for r in data if r["paired"]]
        summary=[dict(name=n,paired_structure_f1=summarize(paired,i)["whole"],**summarize(data,i))
                 for i,n in enumerate(("DGRNA original","DGRNA prune + rescue"))]
        scores=intervals(data,0,1)
        results[folder]=dict(summary=summary,intervals=scores,checkpoint_sha=manifest["checkpoint_sha"])
        text.extend(["## "+folder,"","| Decoder | Paired structure F1 | Verified PK F1 | False calls |",
                     "|---|---:|---:|---:|"])
        for r in summary:
            false="—" if r["false_pk_rate"] is None else "%.2f%%"%(100*r["false_pk_rate"])
            text.append("| {} | {:.4f} | {:.4f} | {} |".format(r["name"],r["paired_structure_f1"],r["verified"],false))
        text.append("")
    atomic(out/"RESULTS.json",results)
    (out/"REPORT.md").write_text("\n".join(text)+"\n")
    print("\n".join(text),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("evaluate","report"))
    parser.add_argument("root",type=Path)
    args=parser.parse_args()
    (evaluate if args.stage=="evaluate" else report)(args.root)
