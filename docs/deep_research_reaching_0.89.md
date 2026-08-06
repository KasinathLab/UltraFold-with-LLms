# Deep Research: Scientific Pathways to Reach 0.85–0.90+ Macro-F1 in RNA Secondary Structure Prediction

## Executive Summary

This document presents the theoretical boundaries, empirical evidence, and actionable architectural pathways to bridge the gap between single-sequence secondary structure prediction (~0.48–0.65 macro-F1) and high-accuracy folding (**0.85–0.90+ macro-F1**).

---

## 1. The Single-Sequence Ceiling (~0.64–0.68)

* **The Historical 0.898 Score**: The historical 0.898 headline was produced on a **family-stratified split** where ~80% of test pairs were 16S rRNA sequences that the model had seen during training (train/test family leakage).
* **The Cross-Family Reality**: On provably unseen RNA sequence families (`bpRNA-new`), pure single-sequence models (whether DGRNA, RiNALMo, EVA, or EternaFold) achieve **0.38 – 0.48** (sequence-only) and **~0.62 – 0.65** (pure thermodynamics).
* **The Fundamental Bottleneck**: Single sequences lack evolutionary covariation. Without a physical structure map or evolutionary alignment, thermodynamics and neural representations reach an upper ceiling around 0.65.

---

## 2. Five Proven Scientific Levers to Reach 0.85–0.90+ Macro-F1

```
[ Single-Seq Baseline (~0.48) ] 
          │
          ├──► + Thermodynamic MEA / Physics Fusion (Stage B/C) ──► ~0.65
          │
          ├──► + Experimental Probing Data (DMS / SHAPE) ──────────► 0.85 – 0.90+  [Lever 1]
          │
          ├──► + Evolutionary Covariation (MSAs / Infernal CMs) ──► 0.85 – 0.92   [Lever 2]
          │
          ├──► + Backbone Fine-Tuning (LoRA / Mamba2 Unfreeze) ────► ~0.70 – 0.75  [Lever 3]
          │
          └──► + Multi-Engine Physics Ensemble + Pseudoknots ────► ~0.70 – 0.72  [Lever 4 & 5]
```

---

### Lever 1: Experimental Probing Data (SHAPE / DMS-MaPseq Reactivity) → 0.85 – 0.90+
* **Mechanism**: Feed real-world experimental chemical reactivity data (DMS-MaPseq or SHAPE reactivity profiles) into the folding engine as soft pseudo-energy constraints.
* **Analogy**: Trying to draw a 3D floorplan by guessing vs. taking a laser distance measurement of every wall. Chemical reactivity directly pinpoints which bases are unpaired (single-stranded) vs. paired (double-stranded).
* **Implementation Pathway**: Use UltraFold's probing-directed folding module to feed measured SHAPE/DMS reactivities into the DGRNA calibrated probe head.

---

### Lever 2: Evolutionary Covariation (Multiple Sequence Alignments / MSAs) → 0.85 – 0.92
* **Mechanism**: Align thousands of homologous RNA sequences across different species into a Multiple Sequence Alignment (MSA). Base pairs co-evolve across species (e.g., if nucleotide A mutates to G, its partner mutates from U to C to maintain a double-stranded helix).
* **Analogy**: Looking at a single book page written in code vs. comparing 1,000 translated versions of the same book across different languages to deduce the code key.
* **Implementation Pathway**: Build a hybrid model that injects Infernal / Rfam Covariance Model (CM) alignment profiles into the DGRNA pair featurizer.

---

### Lever 3: End-to-End Backbone Fine-Tuning (LoRA / Mamba2 Partial Unfreezing) → ~0.70 – 0.75
* **Mechanism**: Currently, DGRNA's 24 bidirectional Mamba2 layers are **frozen** (locked). Fine-tuning the backbone's linear layers using LoRA (Low-Rank Adaptation with rank r = 32, learning rate 2e-4) allows the 100M-parameter foundation model to adapt its internal representations directly to secondary structure geometry.

---

### Lever 4: Multi-Engine Physics Ensembling → ~0.70
* **Mechanism**: Combine predictions from three independent thermodynamic physics engines (ViennaRNA + EternaFold + RNAstructure) with the DGRNA neural map using Maximum Expected Accuracy (MEA) dynamic programming.

---

### Lever 5: Pseudoknot-Aware Dynamic Programming Decoders → +0.05 to +0.08 Boost
* **Mechanism**: Standard greedy and Nussinov decoders discard pseudoknots (interlocking crossing stems). Using pseudoknot-aware decoders (e.g., max-weight matching) on pseudoknot-annotated datasets (like bpRNA TS0 or RNA3DB) recovers missing crossing base pairs.
