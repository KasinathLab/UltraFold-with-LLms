"""Frozen checkpoint evaluation on the group-separated Broader validation panel."""
import argparse
from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path

THRESHOLDS = (0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65)
CONFIGS = [(method, t) for method in ("greedy", "matching") for t in THRESHOLDS]
BASELINE = ("output_after_training", 3, "greedy", 0.50)


def group_half(group):
    key = ("spyder-pk-decode-v1/" + str(group)).encode()
    return int.from_bytes(hashlib.sha256(key).digest()[:8], "big") % 2


def rows(path):
    with gzip.open(path, "rt") as stream:
        yield from map(json.loads, stream)


def atomic(path, data):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, separators=(",", ":")) + "\n")
    temporary.replace(path)


def metrics(predicted, gold, ge, events):
    tp = len(predicted & gold)
    overall = 2 * tp / (len(predicted) + len(gold)) if predicted or gold else 1.
    pe = events(predicted)
    pp = {p for event in pe for p in event}
    gp = {p for event in ge for p in event}
    verified = {p for event in pe & ge for p in event}
    den = len(pp) + len(gp)
    return [overall, 2 * len(verified) / den if gp else None,
            2 * len(pp & gp) / den if gp else None, len(verified), len(pp), len(gp)]


def run(args):
    import numpy as np
    import torch
    import train_broader as trainer

    C, B, P = trainer.C, trainer.B, trainer.P
    release = trainer.RELEASE
    gate_path = trainer.HERE / "training_inputs.json"
    gate = C.read(gate_path)
    assert gate["status"] == "PASS"
    caches = {"broader": release / "cache", "arm_a": trainer.ARM_A / "cache",
              "v31": trainer.STRICT / "cache"}
    assert all(C.sha(p / "engine.json") == gate["feature_engine_sha256"] for p in caches.values())
    val = release / "validation.jsonl.gz"
    assert C.sha(val) == gate["labels_sha256"]["validation"]
    all_rows = list(rows(val))
    assert Counter((group_half(r["split_group"]), r["has_pk"]) for r in all_rows) == {
        (0, False): 2907, (0, True): 217, (1, False): 2601, (1, True): 217}
    output = release / "analysis/pk_decoder_validation_v1"
    output.mkdir(parents=True, exist_ok=True)
    source = release / "runs/blanca/conditions" / args.family / args.route
    checkpoint = source / ("epoch_%d.pt" % args.epoch)
    sha = C.sha(checkpoint)
    if args.epoch == C.read(source / "summary.json")["best_epoch"]:
        assert sha == C.read(source / "summary.json")["best_checkpoint_sha256"]
    saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
    assert saved["condition"]["family"] == args.family and saved["condition"]["route"] == args.route
    assert saved["condition"]["head_physics"] and saved["condition"]["prediction_direct_physics"]
    torch.set_num_threads(4)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = True
    predictor = P.Predictor(args.family, True)
    predictor.backbone.eval()
    encoding = saved["condition"]["encoding"]
    head, early, late = predictor.build_heads(True, encoding)
    weights = {n:p for n,p in predictor.backbone.named_parameters() if "lora_" in n}
    assert weights.keys() == saved["lora_state_dict"].keys()
    with torch.no_grad():
        for key,p in weights.items():
            p.copy_(saved["lora_state_dict"][key])
    for module,key in ((head,"head_state_dict"),(early,"early_state_dict"),(late,"late_state_dict")):
        module.load_state_dict(saved[key], strict=True)
        module.eval()

    decoder = trainer.fresh.DECODER
    old = {r["id"]: r["predicted_pairs"] for r in C.read(source / ("epoch_%d_dev.json" % args.epoch))["records"]}
    configs = CONFIGS if args.mode == "calibration" else [(args.method, args.threshold)]
    selected = [r for r in all_rows if group_half(r["split_group"]) == (0 if args.mode == "calibration" else 1)]
    if args.mode == "smoke":
        selected = [min((r for r in selected if cond(r)), key=lambda r: r["id"])
                    for cond in (lambda r: r["length"] < 300, lambda r: r["length"] > 1022)]
    tag = "%s_%s_%s_%d_%s_%.2f" % (args.mode,args.family,args.route,args.epoch,args.method,args.threshold)
    directory = output / tag
    directory.mkdir(exist_ok=True)
    lock = dict(checkpoint_sha=sha, gate_sha=C.sha(gate_path), code_sha=C.sha(Path(__file__)),
                split_sha=C.sha(val), configs=configs, ids=[r["id"] for r in selected])
    lockpath = directory / "manifest.json"
    if lockpath.exists():
        assert json.loads(json.dumps(lock)) == C.read(lockpath)
    else:
        atomic(lockpath, lock)

    class Replay:
        def __init__(self):
            self.logits = []
            self.offset = 0
        def forward(self, *values):
            if self.offset == len(self.logits):
                self.logits.append(predictor.forward(*values))
            result = self.logits[self.offset]
            self.offset += 1
            return result

    def predict(row):
        rid = row["id"]
        cache, expected = gate["entries"][rid]
        assert C.sha(caches[cache] / "inputs" / rid[4:6] / (rid + ".npz")) == expected
        raw, valid, prior = trainer.arm.load_example(row,caches[cache])
        signal, valid = P.encode_signal(raw[:,0],valid,encoding)
        replay = Replay()
        params = (replay, head, early, late, row["sequence"], signal, valid, prior, True)
        fused = B.predict_probabilities(*params, True)
        replay.offset = 0
        head_only = B.predict_probabilities(*params, False)
        mask = row.get("label_mask")
        if mask is not None:
            observed = np.array([x == "1" for x in mask])
            for matrix in (fused, head_only, prior):
                matrix[~observed,:] = 0
                matrix[:,~observed] = 0
        gold = {tuple(pair) for pair in row["pairs"] if mask is None or all(mask[i] == "1" for i in pair)}
        ge = decoder.crossing_events(gold)
        historical = decoder.decode(fused, method="greedy")
        base = metrics(historical, gold, ge, decoder.crossing_events)
        result = dict(id=rid, group=row["split_group"], tier=row["tier"], evidence=row["evidence_type"], pk=bool(ge),
                      replay_ok=sorted(historical)==sorted(map(tuple,old[rid])), scores=[])
        for method, threshold in configs:
            effective = method if len(fused) <= 600 else "greedy"
            predicted = decoder.decode(fused, method=effective, threshold=threshold)
            result["scores"].append(metrics(predicted,gold,ge,decoder.crossing_events))
            if args.mode != "calibration":
                result["pairs"] = sorted(predicted)
        result["historical"] = base
        participants = {p for event in ge for p in event}
        valid_crossings = {p for event in decoder.crossing_events(historical) & ge for p in event}
        endpoints = {i:pair for pair in historical for i in pair}
        windows = B.windows(row["length"])
        result["misses"] = [
            dict(pair=(i,j), prior=float(prior[i,j]), head=float(head_only[i,j]), fused=float(fused[i,j]),
                 covered=any(a<=i<j<b for a,b in windows),
                 reason=("separation" if j-i<4 else "threshold" if fused[i,j]<.5 else
                         "partner_conflict" if (i,j) not in historical else "missing_reference_crossing_partner"),
                 conflicts=[endpoints[k] for k in (i,j) if k in endpoints and endpoints[k]!=(i,j)])
            for i,j in sorted(participants-valid_crossings)]
        return result

    with torch.inference_mode():
        for offset in range(0, len(selected), 50):
            part = selected[offset:offset+50]
            path = directory / ("%05d.json" % offset)
            if not path.exists():
                result = [predict(row) for row in part]
                if args.mode == "smoke":
                    assert all(r["replay_ok"] for r in result)
                atomic(path,result)
            print(tag, offset+len(part), len(selected), flush=True)
    atomic(directory / "complete.json", {"rows":len(selected),"checkpoint_sha":sha})


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=("smoke","calibration","confirmation"))
    parser.add_argument("route",choices=("output_after_training","output_during_training"))
    parser.add_argument("epoch",type=int,choices=range(4))
    parser.add_argument("--family",choices=("RiNALMo","DGRNA"),default="RiNALMo")
    parser.add_argument("--method",choices=("greedy","matching"),default="greedy")
    parser.add_argument("--threshold",type=float,default=.5)
    run(parser.parse_args())
