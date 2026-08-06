#!/usr/bin/env python
"""
build_charts.py — separate charts + tables for all 4 models on the 20%
ArchiveII+RNAStralign benchmark (valid-structure decode, real ground truth).

Models:
  EternaFold      = results_eternafold.summary.json            decode 'valid'
  RNAstructure    = results_rnastructure.perseq.jsonl (live)   decode 'valid'
  RiNALMo-native  = results_native.summary.json                decode 'greedy'
  RiNALMo-150/30  = results_product.summary.json               decode 'greedy'

Writes per-model tables (charts/<model>_table.md) + per-model F1 bar charts
(charts/<model>_tier.png, _family.png) and combined comparison (charts/compare_*.png,
charts/COMPARISON.md).
"""
import json, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from benchmark_real import aggregate

HERE=os.path.dirname(os.path.abspath(__file__))
OUT=os.path.join(HERE,"charts"); os.makedirs(OUT, exist_ok=True)
TIERS=["short","medium","long","xl"]

def load_summary(path, dec):
    s=json.load(open(path)); return s[dec], s
def load_live(perseq, dec):
    rows=[]
    for l in open(perseq):
        l=l.strip()
        if not l: continue
        try: rows.append(json.loads(l))
        except: pass
    good=[r for r in rows if r["ok"] and r["n_gt"]>0]
    return aggregate(good, dec), {"n_aggregated":len(good),"n_failed":sum(1 for r in rows if not r["ok"])}

MODELS={}
MODELS["EternaFold"]      = load_summary(os.path.join(HERE,"results_eternafold.summary.json"),"valid")
MODELS["RNAstructure"]    = load_live(os.path.join(HERE,"results_rnastructure.perseq.jsonl"),"valid")
MODELS["RiNALMo-native"]  = load_summary(os.path.join(HERE,"results_native.summary.json"),"greedy")
MODELS["RiNALMo-150/30"]  = load_summary(os.path.join(HERE,"results_product.summary.json"),"greedy")
ORDER=["EternaFold","RNAstructure","RiNALMo-native","RiNALMo-150/30"]
COLORS={"EternaFold":"#4C72B0","RNAstructure":"#55A868","RiNALMo-native":"#C44E52","RiNALMo-150/30":"#8172B3"}

def fam_list():
    fams=set()
    for m in ORDER: fams|=set(MODELS[m][0]["family"].keys())
    # order by n in EternaFold (full)
    ef=MODELS["EternaFold"][0]["family"]
    return sorted(fams, key=lambda f: -ef.get(f,{}).get("n",0))
FAMS=fam_list()

# ---------- per-model markdown tables ----------
def md_table(model):
    agg,meta=MODELS[model]
    lines=[f"## {model}", "", f"_n aggregated = {meta.get('n_aggregated','?')}, failed = {meta.get('n_failed','?')}_", ""]
    lines+=["### By length tier","", "| Tier | n | Precision | Recall | F1 | MCC |","|---|--:|--:|--:|--:|--:|"]
    for t in TIERS:
        v=agg["tier"].get(t)
        if not v: continue
        lines.append(f"| {t} | {v['n']} | {v['micro_precision']:.3f} | {v['micro_recall']:.3f} | {v['micro_f1']:.3f} | {v['micro_mcc']:.3f} |")
    o=agg["overall"]
    lines.append(f"| **overall** | {o['n']} | {o['micro_precision']:.3f} | {o['micro_recall']:.3f} | **{o['micro_f1']:.3f}** | {o['micro_mcc']:.3f} |")
    lines.append(f"\nmacro-F1 (per-seq mean) = **{o['macro_f1']:.3f}**\n")
    lines+=["### By family","","| Family | n | Precision | Recall | F1 |","|---|--:|--:|--:|--:|"]
    for f in FAMS:
        v=agg["family"].get(f)
        if not v: continue
        lines.append(f"| {f} | {v['n']} | {v['micro_precision']:.3f} | {v['micro_recall']:.3f} | {v['micro_f1']:.3f} |")
    return "\n".join(lines)+"\n"

for m in ORDER:
    open(os.path.join(OUT, m.replace("/","_")+"_table.md"),"w").write(md_table(m))

# ---------- per-model charts ----------
def bar(ax, labels, vals, color, title, ylabel="F1"):
    ax.bar(range(len(labels)), vals, color=color)
    ax.set_xticks(range(len(labels))); ax.set_xticklabels(labels, rotation=40, ha="right", fontsize=8)
    ax.set_ylim(0,1); ax.set_ylabel(ylabel); ax.set_title(title, fontsize=10)
    for i,v in enumerate(vals): ax.text(i, v+0.01, f"{v:.2f}", ha="center", fontsize=7)
    ax.grid(axis="y", alpha=0.3)

for m in ORDER:
    agg=MODELS[m][0]
    fig,ax=plt.subplots(figsize=(5,3.2))
    vals=[agg["tier"].get(t,{}).get("micro_f1",0) for t in TIERS]
    bar(ax,TIERS,vals,COLORS[m],f"{m} — F1 by length tier")
    fig.tight_layout(); fig.savefig(os.path.join(OUT,m.replace("/","_")+"_tier.png"),dpi=130); plt.close(fig)
    fig,ax=plt.subplots(figsize=(7,3.4))
    fv=[agg["family"].get(f,{}).get("micro_f1",0) for f in FAMS]
    bar(ax,FAMS,fv,COLORS[m],f"{m} — F1 by family")
    fig.tight_layout(); fig.savefig(os.path.join(OUT,m.replace("/","_")+"_family.png"),dpi=130); plt.close(fig)

# ---------- combined comparison charts ----------
import numpy as np
def grouped(labels, series, title, fname, figsize=(9,4)):
    fig,ax=plt.subplots(figsize=figsize)
    n=len(ORDER); w=0.8/n; x=np.arange(len(labels))
    for i,m in enumerate(ORDER):
        ax.bar(x+i*w-0.4+w/2, series[m], w, label=m, color=COLORS[m])
    ax.set_xticks(x); ax.set_xticklabels(labels, rotation=40, ha="right", fontsize=8)
    ax.set_ylim(0,1); ax.set_ylabel("micro-F1"); ax.set_title(title, fontsize=11)
    ax.legend(fontsize=8, ncol=2); ax.grid(axis="y", alpha=0.3)
    fig.tight_layout(); fig.savefig(os.path.join(OUT,fname),dpi=140); plt.close(fig)

grouped(TIERS, {m:[MODELS[m][0]["tier"].get(t,{}).get("micro_f1",0) for t in TIERS] for m in ORDER},
        "4-model comparison — F1 by length tier", "compare_tier.png", (8,4))
grouped(FAMS, {m:[MODELS[m][0]["family"].get(f,{}).get("micro_f1",0) for f in FAMS] for m in ORDER},
        "4-model comparison — F1 by family", "compare_family.png", (11,4.5))

# overall bar
fig,ax=plt.subplots(figsize=(6,3.5))
ov=[MODELS[m][0]["overall"]["micro_f1"] for m in ORDER]
ovm=[MODELS[m][0]["overall"]["macro_f1"] for m in ORDER]
x=np.arange(len(ORDER)); w=0.38
ax.bar(x-w/2, ov, w, label="micro-F1", color="#4C72B0")
ax.bar(x+w/2, ovm, w, label="macro-F1", color="#DD8452")
ax.set_xticks(x); ax.set_xticklabels(ORDER, rotation=20, ha="right", fontsize=9)
ax.set_ylim(0,1); ax.set_title("Overall F1 (micro vs macro)"); ax.legend(fontsize=8); ax.grid(axis="y",alpha=0.3)
for i,(a,b) in enumerate(zip(ov,ovm)):
    ax.text(i-w/2,a+0.01,f"{a:.2f}",ha="center",fontsize=7); ax.text(i+w/2,b+0.01,f"{b:.2f}",ha="center",fontsize=7)
fig.tight_layout(); fig.savefig(os.path.join(OUT,"compare_overall.png"),dpi=140); plt.close(fig)

# ---------- combined markdown ----------
L=["# 4-Model Benchmark — Combined Comparison","",
   "20% stratified sample of ArchiveII+RNAStralign (n=8,224), real ground truth, valid-structure decode.",
   "RiNALMo = greedy decode; EternaFold = MEA; RNAstructure = MFE.",""]
L+=["## micro-F1 by length tier","","| Tier | "+" | ".join(ORDER)+" |","|---|"+"|".join("--:" for _ in ORDER)+"|"]
for t in TIERS:
    L.append(f"| {t} | "+" | ".join(f"{MODELS[m][0]['tier'].get(t,{}).get('micro_f1',0):.3f}" for m in ORDER)+" |")
L.append("| **overall** | "+" | ".join(f"**{MODELS[m][0]['overall']['micro_f1']:.3f}**" for m in ORDER)+" |")
L.append("| macro-F1 | "+" | ".join(f"{MODELS[m][0]['overall']['macro_f1']:.3f}" for m in ORDER)+" |")
L+=["","## micro-F1 by family","","| Family | n | "+" | ".join(ORDER)+" |","|---|--:|"+"|".join("--:" for _ in ORDER)+"|"]
ef=MODELS["EternaFold"][0]["family"]
for f in FAMS:
    n=ef.get(f,{}).get("n","?")
    L.append(f"| {f} | {n} | "+" | ".join(f"{MODELS[m][0]['family'].get(f,{}).get('micro_f1',0):.3f}" for m in ORDER)+" |")
L+=["","## Charts","",
    "- compare_tier.png, compare_family.png, compare_overall.png",
    "- per-model: <model>_tier.png, <model>_family.png, <model>_table.md"]
open(os.path.join(OUT,"COMPARISON.md"),"w").write("\n".join(L)+"\n")

print("WROTE charts + tables to", OUT)
print("RNAstructure n_aggregated =", MODELS["RNAstructure"][1]["n_aggregated"], "(xl partial)")
for m in ORDER:
    o=MODELS[m][0]["overall"]; print(f"  {m:16s} overall microF1={o['micro_f1']:.3f} macroF1={o['macro_f1']:.3f} n={o['n']}")
PYEOF=None
