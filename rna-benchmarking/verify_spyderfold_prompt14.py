#!/usr/bin/env python3
import os, sys, json, time, hashlib
import numpy as np
import torch

REPAIR_WORKTREE = "/mnt/work_1/vemu9934/UltraFold-with-LLms-reactivity-repair-v1"
MAIN_REPO = "/mnt/work_1/vemu9934/UltraFold-with-LLms"
BENCH_DIR = os.path.join(MAIN_REPO, "rna-benchmarking")
REPAIR_BENCH = os.path.join(REPAIR_WORKTREE, "rna-benchmarking")

sys.path.insert(0, REPAIR_BENCH)
sys.path.insert(0, os.path.join(REPAIR_BENCH, "third_party", "DGRNA"))

from dgrna_backbone import load_dgrna
from lora_dgrna import inject_lora
from repaired_gating_and_probe import CorrectedMultiScaleReactivityGate, RepairedPhysicsProbeHead
import physics_features as pf
import benchmark_real as B

device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Device: {device}", flush=True)

SPYDERFOLD_CKPT = "/mnt/work_1/vemu9934/UltraFold-with-LLms/rna-benchmarking/prompt fourteen/run_20260827_071151/runA/best_val.pt"
DGRNA_CKPT = "/home/vemu9934/.cache/torch/hub/checkpoints/checkpoint_best_100M.pt"
BPP_DIR = os.path.join(BENCH_DIR, "data_bpp_eternafold")

# Load model
bA, aA, _ = load_dgrna(device, fresh=True)
loraA = inject_lora(bA, r=32, alpha=32.0, targets=("in_proj", "out_proj", "attn_layers", "hidden_fc"), verbose=False)
gA = CorrectedMultiScaleReactivityGate(embed_dim=768, hidden_dim=256, kernel_size=5).to(device)
pA = RepairedPhysicsProbeHead(in_dim=768, hidden=128, n_blocks=4, kernel=5).to(device)

stA = torch.load(SPYDERFOLD_CKPT, map_location=device, weights_only=False)
for n, p in bA.named_parameters():
    if "lora_" in n and n in stA["backbone_lora"]:
        p.data.copy_(stA["backbone_lora"][n].to(device))
pA.load_state_dict(stA["probe"])
bA.eval(); gA.eval(); pA.eval()
batch_conv = aA.get_batch_converter()

# Load Prompt-14 dev set
dev_ids_file = os.path.join(BENCH_DIR, "prompt fourteen", "run_20260827_071151", "full_run", "dev_ids.txt")
dev_ids = [line.strip() for line in open(dev_ids_file) if line.strip()]
print(f"Loaded {len(dev_ids)} dev IDs", flush=True)

db_full = json.load(open(os.path.join(BENCH_DIR, "dataset_35374_plus_22_WITH_SHAPE.json")))
db_dict = {r["id"]: r for r in db_full if "id" in r}

def get_canonical_bpp(rid, seq):
    bpp_p = os.path.join(BPP_DIR, f"{rid}.npy")
    if os.path.exists(bpp_p):
        try:
            mat = np.load(bpp_p)
            if mat.shape == (len(seq), len(seq)):
                return mat
        except Exception:
            pass
    return pf.bpp_matrix(seq, backend="vienna")

tier_f1s = {"Short": [], "Medium": [], "Long": [], "XL": []}
overall_f1s = []

t0 = time.time()
for idx, rid in enumerate(dev_ids):
    rec = db_dict.get(rid)
    if not rec: continue
    seq = rec["sequence"].strip().upper().replace("T", "U")
    ss = rec.get("secondary_structure") or rec.get("structure") or ""
    L = len(seq)
    gold = set((int(min(i, j)), int(max(i, j))) for i, j in B.db_to_pairs(ss) if abs(j - i) >= 4)
    tier = "Short" if L <= 150 else ("Medium" if L <= 600 else ("Long" if L <= 1200 else "XL"))
    
    bpp_mat = get_canonical_bpp(rid, seq)
    bpp_t = torch.from_numpy(bpp_mat).unsqueeze(0).to(device)
    _, _, toks = batch_conv([("x", seq)])
    toks = toks.to(device)
    
    with torch.no_grad():
        tok_emb = bA.backbone.embedding(toks)
        fused_emb, _ = gA(tok_emb, use_reactivity=False)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = bA(inputs_embeds=fused_emb)
        h = out[0].float()[1:1 + L].unsqueeze(0)
        logits = pA(h, bpp_t, use_reactivity=False)[0]
        prob_mat = torch.sigmoid(logits).float().cpu().numpy()
        prob_sym = (prob_mat + prob_mat.T) / 2.0
        pred_spyder = B.pairs_deployed(prob_sym, tau=0.5, dp_maxlen=600, min_sep=4)
        pred_spyder = set((int(min(i, j)), int(max(i, j))) for i, j in pred_spyder if abs(j - i) >= 4)
        met = B.metrics(pred_spyder, gold, L, min_sep=4)
        f1 = met["f1"]
        
    tier_f1s[tier].append(f1)
    overall_f1s.append(f1)
    
    if (idx + 1) % 500 == 0 or (idx + 1) == len(dev_ids):
        print(f"  [Dev Eval {idx+1}/{len(dev_ids)}] current mean F1: {np.mean(overall_f1s):.6f}", flush=True)

print(f"\n=== PROMPT-14 DEV SET REPRODUCTION RESULTS ({time.time() - t0:.2f}s) ===")
print(f"Overall (N={len(overall_f1s)}):  {np.mean(overall_f1s):.6f} (Expected ~0.732988)")
print(f"Short   (N={len(tier_f1s['Short'])}):  {np.mean(tier_f1s['Short']):.6f} (Expected ~0.771648)")
print(f"Medium  (N={len(tier_f1s['Medium'])}):  {np.mean(tier_f1s['Medium']):.6f} (Expected ~0.578281)")
print(f"Long    (N={len(tier_f1s['Long'])}):  {np.mean(tier_f1s['Long']):.6f} (Expected ~0.287256)")
print(f"XL      (N={len(tier_f1s['XL'])}):  {np.mean(tier_f1s['XL']):.6f} (Expected ~0.530815)")
