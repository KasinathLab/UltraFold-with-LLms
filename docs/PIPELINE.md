# UltraFold — Pipeline, Metrics & Data

A reference for understanding (and presenting) how UltraFold works: the end-to-end
pipeline, the folding engines, every metric used, and the provenance and size of all
datasets involved.

> **One-line summary:** Given chemical-probing data for a large RNA, UltraFold predicts
> its secondary structure — and how confident we are at each position — by breaking the
> molecule into overlapping windows that are folded in parallel and stitched back into one model.

---

## 1. The pipeline, end to end

```
  INPUT:  <name>.map   ── per-nucleotide SHAPE/DMS reactivity + sequence
  (from ShapeMapper2)        e.g. ESR1: 3000 nucleotides
        │
        ▼
 ┌──────────────────────────────────────────────────────────────┐
 │ [1] PARTITION  — overlapping windows (physics: 1200 nt/step100 │
 │                  RiNALMo: 150 nt/step 30)                      │
 │   per-window BASE-PAIR PROBABILITIES, reactivity-directed      │
 │   engine = EternaFold | RNAstructure | RiNALMo-ss             │
 │              merge windows ──► merged.dp  (whole-RNA dot plot) │
 └──────────────────────────────────────────────────────────────┘
        │
        ├─► [2] SHANNON ENTROPY per nucleotide ──► shannon.txt
        ├─► [3] extract ≥99%-confident pairs ──► hard constraints
        ▼
 ┌──────────────────────────────────────────────────────────────┐
 │ [4] FOLD  — overlapping windows (3000 nt/step 300)            │
 │   per-window structure → CONSENSUS VOTE (a pair is kept if it  │
 │   appears in >50% of covering windows) ──► merged.ct           │
 └──────────────────────────────────────────────────────────────┘
        │
        ├─► [5] low-SHAPE + low-Shannon = "well-determined" regions
        └─► [6] arc diagrams + circle/Shannon plots
```

**Why windows?** A multi-thousand-nucleotide RNA is too big to fold as one unit (folding
scales ~O(n³)) and the algorithms lose accuracy over long spans. Windows make folding
parallelizable *and* more accurate locally — and, for the LLM engine, they keep each chunk
inside the model's effective context. The cost: a base pair spanning farther than a window
cannot be represented (a known, documented limitation of the windowed-consensus design).

**The two halves:**

- **Partition** (`generateAndRunPartition*` in [../src/ultrafold/Ultrafold.py](../src/ultrafold/Ultrafold.py))
  produces a *probability* for every possible pair — a soft, ensemble view. This feeds the
  Shannon-entropy analysis and the confident-pair constraints.
- **Fold** (`generateAndRunFold*`) commits to a single best structure, built by consensus
  across overlapping windows.

**Key outputs** (`results/`): `merged_*.dp` (pairing probabilities), `merged_*.ct` (the
structure), `shannon_*.txt` (per-nt entropy), arc/circle figures, and
`run_manifest_*.txt` (full provenance of how the run was produced).

---

## 2. The three folding engines

The conceptual contrast: **physics engines compute base-pairing from energy rules; the LLM
engine predicts it from patterns learned across millions of RNA sequences.**

| Engine | Pair probabilities from… | Uses SHAPE/DMS data? | Role |
|---|---|---|---|
| **EternaFold** (physics) | Partition function over thermodynamic + learned parameters | ✅ as learned `--evidence` | Default; the probing-directed baseline |
| **RNAstructure** (physics) | Boltzmann partition function / free-energy minimization | ✅ as pseudo-energy (`-sh` / `-dmsnt`) | Mathews-lab cross-check; native hard constraints, max-distance, pseudoknots |
| **RiNALMo-ss** (LLM) | A 650M-parameter RNA language model's trained secondary-structure (contact) head, per window | ✅ re-injected as an accessibility veto/penalty | LLM-native, evidence-aware engine |

> **The RiNALMo hybrid** swaps the physics engine for RiNALMo's trained SS head but keeps the
> experimental data in the loop: high-reactivity (accessible) nucleotides are down-weighted /
> vetoed from pairing, so the chemistry can override the model. This is what keeps it
> *probing-directed* rather than sequence-only.

---

## 3. Every metric, in two groups

### Group A — signals *inside* the pipeline (what UltraFold computes)

| Metric | What it is | What it tells you |
|---|---|---|
| **SHAPE/DMS reactivity** | Per-nucleotide value from ShapeMapper (≈0 → 2+). High = flexible/accessible → likely **unpaired**; low = constrained → likely **paired**. `-999` = no data. | The experimental evidence — the input signal that makes UltraFold "probing-directed." |
| **Base-pairing probability** | For each pair (i,j), the probability they pair. Stored as `−log10(p)` in `.dp` (small number = high probability). | The soft, ensemble structure. |
| **Shannon entropy** (per nt) | `S_i = −Σ_j p_ij · log10(p_ij)` over a nucleotide's possible partners. | **Certainty.** Low entropy = one dominant pairing state (well-determined); high entropy = structurally ambiguous. |
| **99% confidence threshold** | Pairs with p ≥ 0.99 | Promoted to *hard constraints* the fold step must honor. |
| **Consensus / >50% overlap vote** | A pair survives only if predicted in a majority of the windows covering it | Noise filter that stitches windows into one structure. |
| **"Well-determined" regions** | Nucleotides that are both **low-reactivity** (structured) **and** low-Shannon (confident) | The trustworthy parts of the model — the biologically interpretable regions. |

### Group B — evaluation metrics (how a prediction is *scored*)

A predicted structure is treated as a **binary classification on the contact matrix**: for
every nucleotide pair (i,j) with |i−j| ≥ 4, did we correctly call it paired (1) or not (0)?
This gives True/False Positives and Negatives (TP/FP/FN/TN).

| Metric | Formula | Why it's used |
|---|---|---|
| **Precision** | TP / (TP+FP) | Of the pairs we predicted, how many are real? (Fidelity.) |
| **Recall** (sensitivity) | TP / (TP+FN) | Of the real pairs, how many did we find? (Coverage.) |
| **F1** | 2·(P·R) / (P+R) | Single balanced score; harmonic mean of precision & recall. |
| **MCC** (Matthews Correlation Coefficient) | (TP·TN − FP·FN) / √[(TP+FP)(TP+FN)(TN+FP)(TN+FN)] | **The robust metric for sparse data.** A 350-nt RNA has ~60,000 candidate pairs but only ~50 real ones — accuracy is meaningless and even F1 can mislead; MCC accounts for all four confusion quadrants. |
| **Jaccard similarity** | \|A∩B\| / \|A∪B\| of two pair sets | Measures overlap between engines (e.g. EternaFold vs RiNALMo vs hybrid) in [../tools/compare_folding.py](../tools/compare_folding.py). |
| **AUROC (reactivity → unpaired)** | Area under ROC using reactivity to predict "unpaired" | **Evidence-consistency:** does the predicted structure agree with the chemistry? |
| **Sham-control test** | Run with real reactivity vs. all-no-data; compare the structures | **Proof the hybrid actually uses the data** — distinguishes a genuinely evidence-aware model from a sequence-only one in disguise. |

---

## 4. The data — provenance and quantities

Three distinct datasets play different roles. **Do not conflate them.**

### (a) The experimental RNA — *what UltraFold folds*

- **Human *ESR1* (estrogen receptor 1) mRNA**, first **3,000 nucleotides**, probed with **DMS**
  (dimethyl sulfate) and processed by **ShapeMapper 2** into the `.map` file
  ([../examples/ESR1/](../examples/ESR1/)).
- Validation/regression slice: **1,650 nt** ([../tests/data/esr1_1650.map](../tests/data/esr1_1650.map)) —
  **1,572 nucleotides carry a real DMS value; 78 are no-data** (`-999`, ≈4.7%).
- **Provenance note (state honestly):** this is bundled Weeks-Lab–lineage example data
  (SuperFold / ShapeMapper2). The repo does **not** cite a specific GEO/SRA accession or
  publication for this exact experiment — attribute it as "DMS probing of human ESR1 mRNA,
  ShapeMapper2-derived (bundled example data)."
- **Validation scope: n = 1 molecule**, scored against *computational* reference structures
  (EternaFold golden ≈ 313 pairs; RNAstructure golden ≈ 137 pairs), not experimental
  (crystallographic) ground truth.

### (b) The benchmark mock dataset — *for the model-comparison study*

From [../rna-benchmarking/mock_dataset.py](../rna-benchmarking/mock_dataset.py): sequences are
**synthetically generated**, not experimental — a dot-bracket template is filled with random
canonical/wobble pairs (fixed random seeds). Three length tiers + two case studies:

- **Short** (40 nt, single hairpin), **Medium** (120 nt, multi-stem), **Long** (350 nt, complex multi-stem).
- Case studies: **TERRA G-quadruplex** (24 nt) and a **(GU)₁₂ wobble hairpin** (24 nt) — chosen
  to expose where LLMs fail (non-canonical / Hoogsteen pairs).
- **Amount: 3 synthetic sequences + 2 case studies.** Because the "ground truth" is the template,
  the benchmark F1/MCC numbers are *directional*, not real-world performance.

### (c) The LLM training corpora — *where the models "learned RNA"*

(Collected by the model authors, not in this project.)

- **RiNALMo (650M params)** — pre-trained on **36 million** unique non-coding RNA sequences from
  **RNAcentral**, augmented with Rfam, *nt*, and Ensembl (clustered into ~17M groups via MMSeqs2);
  a BERT-style encoder (RoPE, SwiGLU, FlashAttention-2). The secondary-structure head was
  fine-tuned on bpRNA / PDB-style structure datasets.
  ([Nature Communications 2025](https://www.nature.com/articles/s41467-025-60872-5) ·
  [arXiv:2403.00043](https://arxiv.org/abs/2403.00043))
- **RNA-FM (100M params)** — pre-trained on **23.7 million** ncRNA sequences from **RNAcentral**;
  a 12-layer BERT encoder with masked-token prediction, yielding 640-d embeddings.
  ([RNA-FM, ml4bio](https://github.com/ml4bio/RNA-FM) ·
  [arXiv:2204.00300](https://ar5iv.labs.arxiv.org/html/2204.00300))

---

## 5. At-a-glance summary

- **Pipeline:** probing data → windowed **partition** (pair probabilities + Shannon entropy +
  99% constraints) → windowed **fold** (consensus structure) → well-determined regions + figures.
- **Engines:** EternaFold / RNAstructure (physics, energy-based) vs. **RiNALMo-ss** (LLM, learned
  from 36M sequences) — the evidence-aware hybrid.
- **Pipeline metrics:** reactivity, base-pair probability, **Shannon entropy** (certainty),
  consensus vote.
- **Evaluation metrics:** Precision / Recall / F1, **MCC** (robust to sparsity), Jaccard,
  **AUROC** + **sham control** (evidence-awareness proof).
- **Data:** experimental = ESR1 DMS, 3000 nt (1650-nt validation slice, n=1); benchmark =
  3 synthetic tiers (40 / 120 / 350 nt) + 2 case studies; LLM training = 36M (RiNALMo) /
  23.7M (RNA-FM) ncRNA sequences from RNAcentral.

---

*See also: [file_formats.md](file_formats.md) (the `.map` / `.dp` / `.ct` formats),
[external_tools.md](external_tools.md) (engine binaries & `DATAPATH`), and the main
[README](../README.md).*
