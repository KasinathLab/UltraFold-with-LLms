"""Post-selection measured-SHAPE Weeks22 evaluation of the new checkpoints."""
import gc
import importlib.util
import sys
import numpy as np
import common as C

sys.path.insert(0, str(C.RUN / 'src'))
import train as T
import torch

FIXED = C.BENCH / 'shape_guided_physics_weeks22_20261009_v1'
OLD_COMPARISON = C.BENCH / 'four_method_input_comparison_20261006_v1'
spec = importlib.util.spec_from_file_location('matched_physics_evaluation', FIXED/'experiment.py')
X = importlib.util.module_from_spec(spec)
spec.loader.exec_module(X)


def aggregate(records):
    return dict(n=len(records), macro_f1=float(np.mean([r['metrics']['f1'] for r in records])))


def main():
    T.verify_lock()
    assert C.read(C.RUN/'physics_verification.json')['status'] == 'PASS'
    panel = C.read(OLD_COMPARISON/'panels/weeks.json')
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.manual_seed(20260912)
    summaries = []
    all_records = []
    figure_rows = []
    for cond in C.read(C.RUN/'approved_plan.json')['matrix']:
        method = cond['family']
        folder = C.RUN/'conditions'/cond['id']
        result = C.read(folder/'summary.json')
        assert not result['smoke'] and result['status'] == 'COMPLETE'
        assert result['physics_manifest_sha256'] == C.sha(C.RUN/'physics_manifest.tsv')
        assert result['best_checkpoint_sha256'] == C.sha(folder/'best.pt')
        checkpoint = torch.load(folder/'best.pt', map_location='cpu', weights_only=False)
        pred = T.P.Predictor(method, True)
        head, early, late = pred.build_heads(True, cond['encoding'])
        own = {name:p for name,p in pred.backbone.named_parameters() if 'lora_' in name}
        assert own.keys() == checkpoint['lora_state_dict'].keys()
        with torch.no_grad():
            for name, tensor in checkpoint['lora_state_dict'].items():
                own[name].copy_(tensor)
        for module, field in [(head,'head_state_dict'),(early,'early_state_dict'),(late,'late_state_dict')]:
            module.load_state_dict(checkpoint[field])
        for module in (pred.backbone, head, early, late):
            module.eval().requires_grad_(False)
        del checkpoint, own
        records = []
        destination = C.RUN/'weeks22'/method
        destination.mkdir(parents=True, exist_ok=True)
        with torch.inference_mode():
            for row in panel:
                key = X.key(row)
                bpp_path = FIXED/'bpp/RNAstructure/shape_physics'/(key+'.npy')
                metadata = C.read(bpp_path.with_suffix('.json'))
                assert C.sha(bpp_path) == metadata['bpp_sha256']
                prob, pairs = X.predict(torch,T,pred,head,early,late,row,np.load(bpp_path))
                gold = {(i,j) for i,j in row['pairs'] if j-i>=4}
                endpoints = [i for pair in pairs for i in pair]
                assert len(endpoints) == len(set(endpoints))
                metrics = T.pair_metrics(pairs,gold)
                p = destination/(key+'.prob.npy')
                np.save(p,prob,allow_pickle=False)
                record = dict(method=method,rna_id=row['id'],length=row['length'],
                    tier='S' if row['length']<=300 else 'M' if row['length']<=600 else 'L' if row['length']<=1000 else 'XL',
                    metrics=metrics,predicted_pairs=sorted(pairs),checkpoint_sha256=result['best_checkpoint_sha256'],
                    bpp_sha256=metadata['bpp_sha256'],probability_path=str(p),probability_sha256=C.sha(p))
                C.save(destination/(key+'.json'),record)
                records.append(record)
        summary = dict(method=method,condition=cond['id'],best_epoch=result['best_epoch'],
            dev_macro_f1=result['best_dev_macro_f1'],weeks=aggregate(records),
            tiers={tier:aggregate([r for r in records if r['tier']==tier]) for tier in ['S','M','XL']},
            checkpoint_sha256=result['best_checkpoint_sha256'])
        summaries.append(summary)
        all_records.extend(records)
        assert C.sha(folder/'best.pt') == result['best_checkpoint_sha256']
        if method == 'DGRNA':
            sys.modules['rnet_dgrna_loader']._CACHE.clear()
        del pred,head,early,late
        gc.collect()
        torch.cuda.empty_cache()
    assert len(all_records) == 44
    for r in all_records:
        assert C.sha(r['probability_path']) == r['probability_sha256']
        row = next(x for x in panel if x['id']==r['rna_id'])
        pairs = T.D.pairs_deployed(np.load(r['probability_path']),.5,dp_maxlen=600,min_sep=4)
        assert pairs == {tuple(p) for p in r['predicted_pairs']}
        assert T.pair_metrics(pairs,{(i,j) for i,j in row['pairs'] if j-i>=4}) == r['metrics']
    T.verify_lock()
    C.save(C.RUN/'weeks22_summary.json',dict(status='COMPLETE',summaries=summaries,
        selection='Original dev1756 only; Weeks22 never selects checkpoints or parameters',utc=C.utc()))
    C.save(C.RUN/'weeks22_per_rna.json',all_records)
    report = ['# RNAstructure + RNet SHAPE: freshly trained models','',
        '| Model | Best epoch | Dev1756 F1 | Weeks22 measured SHAPE F1 |',
        '|---|---:|---:|---:|']
    for s in summaries:
        report.append(f'| {s["method"]} | {s["best_epoch"]} | {s["dev_macro_f1"]:.4f} | {s["weeks"]["macro_f1"]:.4f} |')
    report += ['', 'Three epochs, one seed, same 33,356 train / 1,756 dev split and original initializers. LoRA, prediction head and SHAPE adapters trained; foundation weights frozen.',
        '', 'Training and dev physics use cached numeric RNet 2A3. Weeks physics uses measured SHAPE. Both use RNAstructure slope1.8/intercept-0.6/distance600.',
        '', 'No experimental Weeks SHAPE or reference is added to training. Existing exact/containment overlap and unknown pretraining exposure remain; these are internal-dev and public-transfer results.',
        '', 'Same binary DGRNA / continuous RiNALMo adapters and structural decoder. Long Weeks inputs retain the original 1000-nt/stride512 windows and complete references. Native priors are not full SuperFold assembly.']
    (C.RUN/'COMPARISON_REPORT.md').write_text('\n'.join(report)+'\n')
    C.save(C.RUN/'weeks22_verification.json',dict(status='PASS',predictions=44,
        checkpoint_hashes_verified=True,all_probabilities_redecoded=True,all_metrics_recomputed=True,
        source_and_input_locks_unchanged=True,utc=C.utc()))
    print('POST-SELECTION WEEKS22 EVALUATION VERIFIED',summaries,flush=True)


if __name__ == '__main__':
    main()
