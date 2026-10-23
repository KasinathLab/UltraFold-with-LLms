"""Snapshot the matched trainer and apply the declared physics-source changes."""
from pathlib import Path
import difflib
import json
import shutil

RUN = Path(__file__).resolve().parent
OLD = RUN.parent / 'rnet_training_20261003_v1'
SRC = RUN / 'src'
SRC.mkdir(exist_ok=True)
for name in ['rnet_pipeline.py', 'rnet_common.py', 'locked_decoder.py']:
    shutil.copyfile(OLD / 'src' / name, SRC / name)


def replace(text, old, new):
    assert text.count(old) == 1, old[:120]
    return text.replace(old, new)


original = (OLD / 'src/train.py').read_text()
text = replace(original,
    "self.bpp_rows = {r['rna_id']:r for r in read_rows(BENCH/'professor unified dgrna rinalmo/dgrna/DGRNA_FULL_BPP_MANIFEST.tsv')}",
    "physics_manifest = RUN / ('inputs/pilot_bpp_manifest.tsv' if smoke else 'physics_manifest.tsv')\n"
    "        self.physics_manifest_sha = R.sha(physics_manifest)\n"
    "        if not smoke:\n"
    "            physics_verification = json.loads((RUN/'physics_verification.json').read_text())\n"
    "            assert physics_verification['status']=='PASS' and physics_verification['rows']==35112\n"
    "            assert physics_verification['manifest_sha256']==self.physics_manifest_sha\n"
    "        self.bpp_rows = {r['rna_id']:r for r in read_rows(physics_manifest)}")
text = replace(text, "return dict(schema=1,condition=self.cond,smoke=self.smoke,lock_sha256=self.lock_sha,cursor=dict(self.cursor),",
    "return dict(schema=2,condition=self.cond,smoke=self.smoke,lock_sha256=self.lock_sha,\n"
    "            physics_manifest_sha256=self.physics_manifest_sha,cursor=dict(self.cursor),")
text = replace(text, "def restore(self, checkpoint, optimizer=True):\n        self.load_lora(checkpoint['lora_state_dict'])",
    "def restore(self, checkpoint, optimizer=True):\n"
    "        assert checkpoint['physics_manifest_sha256']==self.physics_manifest_sha, 'Physics identity changed'\n"
    "        self.load_lora(checkpoint['lora_state_dict'])")
start = text.index("        diagnostics=json.loads((RUN/'inputs/diagnostics.json').read_text())")
end = text.index("        result=dict(status='COMPLETE'", start)
text = text[:start] + text[end:]
text = replace(text, "best_checkpoint_sha256=R.sha(self.output/'best.pt'),legacy_diagnostic=diagnostic_metrics,\n            diagnostic_policy='Predicted RNet 2A3; six previously inspected RNAs; descriptive only, never selected on these',",
    "best_checkpoint_sha256=R.sha(self.output/'best.pt'),\n"
    "            physics_manifest_sha256=self.physics_manifest_sha,\n"
    "            physics='RNAstructure with cached RNet column-0 numeric SHAPE; no structure-derived signal',")
text = replace(text, "target_signal='Cached RNet column-0 2A3 only; original proxy is excluded'))",
    "target_signal='Cached RNet column-0 2A3 only; original proxy is excluded',\n"
    "                    physics='RNAstructure + numeric RNet 2A3',physics_manifest_sha256=self.physics_manifest_sha))")
(SRC / 'train.py').write_text(text)
(RUN / 'TRAINER_SOURCE_DIFF.patch').write_text(''.join(difflib.unified_diff(
    original.splitlines(True), text.splitlines(True), fromfile=str(OLD/'src/train.py'), tofile=str(SRC/'train.py'))))

worker = (OLD / 'src/worker.py').read_text().replace('total_conditions=18', 'total_conditions=len(matrix)')
worker = worker.replace('completed_conditions=18', 'completed_conditions=len(matrix)')
worker = replace(worker, "    atomic_json(RUN/'final_results.json',dict(status='COMPLETE',conditions=finished,finished_utc=utc()))",
    "    atomic_json(RUN/'final_results.json',dict(status='TRAINING_COMPLETE',conditions=finished,finished_utc=utc()))\n"
    "    subprocess.run([sys.executable,'-u',str(RUN/'evaluate_weeks.py')],cwd=RUN,check=True)\n"
    "    final=json.loads((RUN/'final_results.json').read_text())\n"
    "    final.update(status='COMPLETE',weeks22=json.loads((RUN/'weeks22_summary.json').read_text()))\n"
    "    atomic_json(RUN/'final_results.json',final)")
(SRC / 'worker.py').write_text(worker)

validator = (OLD / 'src/validate_launch.py').read_text()
validator = validator.replace("'/18'", "'/2'").replace('conditions_passed=18', 'conditions_passed=len(completed)')
validator = validator.replace('includes_six_diagnostic_predictions=True,', 'includes_six_diagnostic_predictions=False,')
(SRC / 'validate_launch.py').write_text(validator)

for name in ['conditions', 'smoke', 'inputs']:
    (RUN / name).mkdir(exist_ok=True)
matrix = []
for number, family, encoding in [(1, 'DGRNA', 'binary'), (2, 'RiNALMo', 'continuous')]:
    matrix.append(dict(family=family, lora=True, encoding=encoding, physics=True,
        epochs=3, seeds=1, fresh_initialization=True,
        id=f'{number:02}_{family}_loraON_{encoding}_RNAstructure_SHAPE'))
(RUN / 'approved_plan.json').write_text(json.dumps(dict(
    status='USER_APPROVED_20261010', request='Full training for RNAstructure SHAPE in DGRNA and RiNALMo',
    matrix=matrix, source='Original matched protocol; only physics source changes',
    seed_DGRNA=20260914, seed_RiNALMo=20260912, train_rnas=33356, dev_rnas=1756,
    shape_source_training='Existing official RNet 2A3 cache; numeric values go to physics',
    shape_source_weeks='Measured experimental SHAPE; only post-selection evaluation',
    physics=dict(engine='RNAstructure 6.6', slope=1.8, intercept=-.6, temperature_K=310.15,
                 maxdistance=600, sparse_cutoff=.001, storage='float16 symmetric full-RNA matrix'),
    ambiguous_policy='Original sequences preserved; native sidecars encode non-ACGU symbols as N unknown; entire RNet profile remains MISSING',
    missing_policy='Native invalid/negative numeric evidence is missing; if all missing, native sequence-only partition; no rows dropped',
    selection='Highest structural macro-F1 on the same original dev1756; tau0.5 minsep4, DP<=600 else greedy',
    exposure='Internal length-stratified split, not proven family/clan disjoint; Weeks panel already inspected and overlaps training',
    initialization='Same original head/adapter/DGRNA LoRA initializers and RiNALMo seed; no trained best.pt warm start',
    preserve_historical_outputs=True), indent=2) + '\n')
print('ISOLATED SOURCE AND TWO-CONDITION PLAN READY')
