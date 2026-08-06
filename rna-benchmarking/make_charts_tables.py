#!/usr/bin/env python
"""
make_charts_tables.py — build per-model + combined CHARTS and TABLES for the four
secondary-structure engines benchmarked on the identical 20% ArchiveII+RNAStralign
sample (real ground-truth structures).

Models (all scored on their VALID one-structure-per-base output, the fair cross-
engine comparison):
  - EternaFold        results_eternafold.summary.json   decode 'valid'  (MEA)
  - RNAstructure      results_rnastructure.summary.json decode 'valid'  (MFE)
  - RiNALMo native    results_native.summary.json       decode 'greedy'
  - RiNALMo 150/30    results_product.summary.json      decode 'greedy'

Outputs:
  charts/<model>_by_tier.png, charts/<model>_by_family.png     (per-model)
  charts/ALL_by_tier.png, charts/ALL_by_family.png             (combined)
  BENCHMARK_4MODEL_tables.md                                   (all tables)
"""
from __future__ import annotations
import json, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE=os.path.dirname(os.path.abspath(__file__))
CHARTS=os.path.join(HERE,"charts"); os.makedirs(CHARTS, exist_ok=True)

MODELS=[  # (key, label, summary file, decode)
    ("eternafold", "EternaFold (physics, MEA g=2)",    "results_eternafold_g2.summary.json", "valid"),
    ("rnastructure","RNAstructure (physics, MFE)",     "results_rnastructure.summary.json", "valid"),
    ("rin_shipped","RiNALMo shipped (150/30, t=0.5)",  "results_product.summary.json",       "greedy"),
    ("rin_tuned",  "RiNALMo tuned (adaptive, t=0.1)",  "results_rinalmo_tuned.summary.json", "greedy"),
]
# EternaFold gamma before/after: gamma=6 (CONTRAfold default) vs gamma=2 (F1-optimal)
EFOLD_GAMMA=[("g=6 (default)","results_eternafold.summary.json"),
             ("g=2 (optimal)","results_eternafold_g2.summary.json")]
# RiNALMo shipped->tuned before/after (150/30 t=0.5  ->  adaptive-window t=0.1)
RIN_TUNE=[("shipped (150/30, t=0.5)","results_product.summary.json"),
          ("tuned (adaptive, t=0.1)","results_rinalmo_tuned.summary.json")]
TIERS=["short","medium","long","xl"]
COLORS={"eternafold":"#4C72B0","rnastructure":"#55A868","rin_shipped":"#C44E52","rin_tuned":"#8172B3"}

def load():
    out={}
    for key,label,fn,dec in MODELS:
        p=os.path.join(HERE,fn)
        if os.path.exists(p):
            out[key]=(label, json.load(open(p)), dec)
    return out

def tier_f1(s,dec):
    return [s[dec]["tier"].get(t,{}).get("micro_f1",0.0) for t in TIERS]
def fam_dict(s,dec):
    return {f:v["micro_f1"] for f,v in s[dec]["family"].items()}

# ---------------- per-model charts ----------------
def per_model_charts(data):
    for key,(label,s,dec) in data.items():
        # by tier
        vals=tier_f1(s,dec)
        fig,ax=plt.subplots(figsize=(6,4))
        ax.bar(TIERS, vals, color=COLORS[key])
        for i,v in enumerate(vals): ax.text(i,v+0.01,f"{v:.2f}",ha="center",fontsize=9)
        ax.set_ylim(0,1); ax.set_ylabel("micro-F1"); ax.set_title(f"{label}\nF1 by length tier")
        ax.grid(axis="y",alpha=0.3)
        fig.tight_layout(); fig.savefig(os.path.join(CHARTS,f"{key}_by_tier.png"),dpi=130); plt.close(fig)
        # by family
        fd=fam_dict(s,dec)
        fams=sorted(fd, key=lambda f:-s[dec]["family"][f]["n"])
        vals=[fd[f] for f in fams]
        fig,ax=plt.subplots(figsize=(8,4))
        ax.bar(range(len(fams)), vals, color=COLORS[key])
        ax.set_xticks(range(len(fams))); ax.set_xticklabels(fams, rotation=45, ha="right", fontsize=8)
        for i,v in enumerate(vals): ax.text(i,v+0.01,f"{v:.2f}",ha="center",fontsize=7)
        ax.set_ylim(0,1); ax.set_ylabel("micro-F1"); ax.set_title(f"{label}\nF1 by family")
        ax.grid(axis="y",alpha=0.3)
        fig.tight_layout(); fig.savefig(os.path.join(CHARTS,f"{key}_by_family.png"),dpi=130); plt.close(fig)

# ---------------- combined charts ----------------
def combined_charts(data):
    keys=list(data.keys()); n=len(keys); w=0.8/n
    # by tier
    fig,ax=plt.subplots(figsize=(9,5))
    x=np.arange(len(TIERS))
    for i,key in enumerate(keys):
        label,s,dec=data[key]
        ax.bar(x+i*w-0.4+w/2, tier_f1(s,dec), w, label=label, color=COLORS[key])
    ax.set_xticks(x); ax.set_xticklabels([t.upper() for t in TIERS])
    ax.set_ylim(0,1); ax.set_ylabel("micro-F1"); ax.set_title("All models — F1 by length tier (real ground truth, valid-structure decode)")
    ax.legend(fontsize=8); ax.grid(axis="y",alpha=0.3)
    fig.tight_layout(); fig.savefig(os.path.join(CHARTS,"ALL_by_tier.png"),dpi=140); plt.close(fig)
    # by family (union, ordered by size)
    allfam={}
    for key in keys:
        _,s,dec=data[key]
        for f,v in s[dec]["family"].items(): allfam[f]=max(allfam.get(f,0),v["n"])
    fams=sorted(allfam, key=lambda f:-allfam[f])
    fig,ax=plt.subplots(figsize=(13,5)); x=np.arange(len(fams))
    for i,key in enumerate(keys):
        label,s,dec=data[key]; fd=fam_dict(s,dec)
        ax.bar(x+i*w-0.4+w/2, [fd.get(f,0) for f in fams], w, label=label, color=COLORS[key])
    ax.set_xticks(x); ax.set_xticklabels(fams, rotation=45, ha="right", fontsize=8)
    ax.set_ylim(0,1); ax.set_ylabel("micro-F1"); ax.set_title("All models — F1 by family")
    ax.legend(fontsize=8); ax.grid(axis="y",alpha=0.3)
    fig.tight_layout(); fig.savefig(os.path.join(CHARTS,"ALL_by_family.png"),dpi=140); plt.close(fig)

# ---------------- tables (markdown) ----------------
def md_tables(data):
    L=[]
    L.append("# Four-Model RNA Secondary-Structure Benchmark — Tables\n")
    L.append("Identical 20% stratified sample of ArchiveII + RNAStralign (n=8,224, seed 1016), "
             "scored vs **real ground-truth structures**. Each engine uses its valid one-structure "
             "decode (EternaFold MEA, RNAstructure MFE, RiNALMo greedy).\n")
    # overall
    L.append("## Overall\n")
    L.append("| Model | n | micro-P | micro-R | micro-F1 | micro-MCC | macro-F1 |")
    L.append("|---|--:|--:|--:|--:|--:|--:|")
    for key,(label,s,dec) in data.items():
        o=s[dec]["overall"]
        L.append(f"| {label} | {o['n']} | {o['micro_precision']:.3f} | {o['micro_recall']:.3f} | "
                 f"{o['micro_f1']:.3f} | {o['micro_mcc']:.3f} | {o['macro_f1']:.3f} |")
    # per-model per-tier
    for key,(label,s,dec) in data.items():
        L.append(f"\n## {label} — by tier\n")
        L.append("| Tier | n | P | R | F1 | MCC | macro-F1 |")
        L.append("|---|--:|--:|--:|--:|--:|--:|")
        for t in TIERS:
            v=s[dec]["tier"].get(t)
            if not v: continue
            L.append(f"| {t} | {v['n']} | {v['micro_precision']:.3f} | {v['micro_recall']:.3f} | "
                     f"{v['micro_f1']:.3f} | {v['micro_mcc']:.3f} | {v['macro_f1']:.3f} |")
    # combined by tier
    L.append("\n## All models — micro-F1 by tier\n")
    L.append("| Tier | " + " | ".join(data[k][0] for k in data) + " |")
    L.append("|---|" + "|".join("--:" for _ in data) + "|")
    for t in TIERS:
        row=[t]
        for k in data:
            _,s,dec=data[k]; row.append(f"{s[dec]['tier'].get(t,{}).get('micro_f1',0):.3f}")
        L.append("| " + " | ".join(row) + " |")
    # combined by family
    allfam={}
    for k in data:
        _,s,dec=data[k]
        for f,v in s[dec]["family"].items(): allfam[f]=max(allfam.get(f,0),v["n"])
    fams=sorted(allfam,key=lambda f:-allfam[f])
    L.append("\n## All models — micro-F1 by family\n")
    L.append("| Family | n | " + " | ".join(data[k][0] for k in data) + " | best |")
    L.append("|---|--:|" + "|".join("--:" for _ in data) + "|---|")
    for f in fams:
        row=[f, str(allfam[f])]; scores={}
        for k in data:
            _,s,dec=data[k]; v=s[dec]["family"].get(f,{}).get("micro_f1",0); scores[data[k][0]]=v
            row.append(f"{v:.3f}")
        best=max(scores,key=scores.get)
        row.append(best.split(" ")[0])
        L.append("| " + " | ".join(row) + " |")
    # EternaFold gamma before/after (documents the research-peer fix: MEA gamma 6 -> 2)
    gj={lab:json.load(open(os.path.join(HERE,fn))) for lab,fn in EFOLD_GAMMA
        if os.path.exists(os.path.join(HERE,fn))}
    if len(gj)==2:
        L.append("\n## EternaFold MEA gamma: default vs F1-optimal\n")
        L.append("CONTRAfold ships gamma=6 (sensitivity-skewed); gamma=2 is the balanced "
                 "F1-optimal operating point (research-peer audit vs Do 2006 / Wayment-Steele 2022). "
                 "The 4-model tables above use gamma=2.\n")
        L.append("| Slice | g=6 P | g=6 R | g=6 F1 | g=2 P | g=2 R | g=2 F1 | dF1 |")
        L.append("|---|--:|--:|--:|--:|--:|--:|--:|")
        def srow(name, a, b):
            return (f"| {name} | {a['micro_precision']:.3f} | {a['micro_recall']:.3f} | {a['micro_f1']:.3f} "
                    f"| {b['micro_precision']:.3f} | {b['micro_recall']:.3f} | {b['micro_f1']:.3f} "
                    f"| {b['micro_f1']-a['micro_f1']:+.3f} |")
        g6,g2=gj["g=6 (default)"]["valid"], gj["g=2 (optimal)"]["valid"]
        L.append(srow("OVERALL", g6["overall"], g2["overall"]))
        for t in TIERS:
            if t in g6["tier"] and t in g2["tier"]:
                L.append(srow(t, g6["tier"][t], g2["tier"][t]))
    # RiNALMo shipped->tuned before/after (window sweep + validation-tuned tau ablation)
    rj={lab:json.load(open(os.path.join(HERE,fn))) for lab,fn in RIN_TUNE
        if os.path.exists(os.path.join(HERE,fn))}
    if len(rj)==2:
        L.append("\n## RiNALMo shipped vs tuned: window + threshold\n")
        L.append("Shipped = 150/30 windows, tau=0.5. Tuned = per-tier adaptive window "
                 "(medium=400, long/xl=200, short=full) + tau=0.1 (validation F1-optimum). "
                 "Greedy valid-structure decode.\n")
        L.append("| Slice | shipped P | shipped R | shipped F1 | tuned P | tuned R | tuned F1 | dF1 |")
        L.append("|---|--:|--:|--:|--:|--:|--:|--:|")
        ash,atu=rj["shipped (150/30, t=0.5)"]["greedy"], rj["tuned (adaptive, t=0.1)"]["greedy"]
        L.append(srow("OVERALL", ash["overall"], atu["overall"]))
        for t in TIERS:
            if t in ash["tier"] and t in atu["tier"]:
                L.append(srow(t, ash["tier"][t], atu["tier"][t]))
    out=os.path.join(HERE,"BENCHMARK_4MODEL_tables.md")
    open(out,"w").write("\n".join(L)+"\n")
    return out

def main():
    data=load()
    print("models found:", list(data.keys()))
    per_model_charts(data); combined_charts(data)
    md=md_tables(data)
    print("charts ->", CHARTS)
    for fn in sorted(os.listdir(CHARTS)): print("   ", fn)
    print("tables ->", md)

if __name__=="__main__":
    main()
