#!/usr/bin/env python3
import time
import os
import sys
import torch
import torch.nn as nn

BENCH_DIR = "/mnt/work_1/vemu9934/UltraFold-with-LLms/rna-benchmarking"
REPAIR_DIR = "/mnt/work_1/vemu9934/UltraFold-with-LLms/rna-benchmarking/rinalmo professor 6way repair"
HF = "/home/vemu9934/.cache/huggingface/hub/models--multimolecule--rinalmo-giga-ss/snapshots/91fb955de36712b0910b4ea058bb08679eb6edf9"

sys.path.insert(0, BENCH_DIR)
sys.path.insert(0, os.path.join(REPAIR_DIR, "source_evidence"))

from multimolecule import RiNALMoForSecondaryStructurePrediction, RnaTokenizer
from rinalmo_probe_head import RiNALMoProbeHead
from rinalmo_binary_adapter import RiNALMoBinaryEarlyAdapter, RiNALMoBinaryLateAdapter

device = torch.device("cuda")
tok = RnaTokenizer.from_pretrained(HF)
model = RiNALMoForSecondaryStructurePrediction.from_pretrained(HF).to(device).eval()
model.model.embeddings.token_dropout = False
for p in model.parameters():
    p.requires_grad = False

head = RiNALMoProbeHead(1280, 128, physics=True).to(device)
early = RiNALMoBinaryEarlyAdapter(1280).to(device)
late = RiNALMoBinaryLateAdapter(32).to(device)

params = list(head.parameters()) + list(early.parameters()) + list(late.parameters())
opt = torch.optim.AdamW(params, lr=1e-4)
crit = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([50.0], device=device))

seq = "A" * 100
L = 100
enc = tok(seq, return_tensors="pt")
ids = enc["input_ids"].to(device)
T = ids.shape[1]
bpp = torch.rand(1, L, L, device=device)
gt = torch.zeros(1, L, L, device=device)
mask = torch.triu(torch.ones(L, L, device=device), diagonal=4).bool()

b_tok = torch.zeros(1, T, device=device, dtype=torch.long)
v_tok = torch.ones(1, T, device=device, dtype=torch.long)
b_res = torch.zeros(1, L, device=device, dtype=torch.long)
v_res = torch.ones(1, L, device=device, dtype=torch.long)

# Warmup
for _ in range(5):
    word_embeds = model.model.embeddings.word_embeddings(ids)
    fused, _ = early(word_embeds, b_tok, v_tok)
    h = model.model(inputs_embeds=fused).last_hidden_state[:, 1:1+L, :].float()
    logits = head(h, bpp=bpp)
    logits, _ = late(logits, b_res, v_res)
    loss = crit(logits[:, mask], gt[:, mask])
    opt.zero_grad()
    loss.backward()
    opt.step()

torch.cuda.synchronize()
t0 = time.time()
N = 30
for _ in range(N):
    word_embeds = model.model.embeddings.word_embeddings(ids)
    fused, _ = early(word_embeds, b_tok, v_tok)
    h = model.model(inputs_embeds=fused).last_hidden_state[:, 1:1+L, :].float()
    logits = head(h, bpp=bpp)
    logits, _ = late(logits, b_res, v_res)
    loss = crit(logits[:, mask], gt[:, mask])
    opt.zero_grad()
    loss.backward()
    opt.step()
torch.cuda.synchronize()
dt = time.time() - t0

print(f"C5 (full early+late backprop through RiNALMo) on L=100: {dt/N*1000:.2f} ms/step ({N/dt:.1f} steps/s)", flush=True)

# Now test C1 (No early backprop, just probe head backprop)
t0 = time.time()
for _ in range(N):
    with torch.no_grad():
        h = model.model(input_ids=ids).last_hidden_state[:, 1:1+L, :].float()
    logits = head(h, bpp=bpp)
    loss = crit(logits[:, mask], gt[:, mask])
    opt.zero_grad()
    loss.backward()
    opt.step()
torch.cuda.synchronize()
dt = time.time() - t0
print(f"C1 (probe head only backprop) on L=100: {dt/N*1000:.2f} ms/step ({N/dt:.1f} steps/s)", flush=True)
