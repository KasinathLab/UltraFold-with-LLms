# SHAPE-Guided Folding & Global Assembly Roadmap

## 1. Scientific Motivation & Core Paradigm

Predicting RNA secondary structure for long sequences (>1,000 nt) faces a fundamental trade-off:

1. **Neural LLM Representations (DGRNA/RiNALMo)** provide deep, sequence-specific micro-structural precision for local interactions ($\le 320$ nt).
2. **Physics Engines (SuperFold/EternaFold)** provide reliable global macro-topology and long-range domain contacts across the entire sequence.

### The Sliding-Window Dilemma & False Local Pairing
When a long RNA (e.g. 16S rRNA, 1,542 nt) is cut into 320 nt window tiles for neural processing:
* **The Problem**: A letter inside a 320 nt tile whose true structural partner lies outside the window (e.g. Letter 200 pairing with Letter 1,400) is misidentified by local neural heads as an unpaired loop or forced into a **false local hairpin**.
* **The Solution**: Use a **Training-Free Global Assembly Pipeline** that caches the full-length physics+SHAPE base-pairing map and uses an out-of-window partner signal ($R_{\text{out}}$) to suppress false local pairs inside neural window tiles!

---

## 2. Final Held-Out Test Dataset: RME Benchmark Suite

To ensure 100% honest evaluation with real experimental chemical mapping:
* **Dataset**: `shape_benchmark/data/` (8 gold-standard probed molecules).
* **Coverage**: 100% of sequences have real wet-lab experimental chemical mapping profiles (`.shape` / `.map` files) and accepted crystal/NMR 2D ground-truth structures.

### Dataset Breakdown:
| Molecule | Length | Probing Type | Non-Zero Positions | Ground-Truth Source |
| :--- | :--- | :--- | :--- | :--- |
| **16S rRNA** | 1,542 nt | SHAPE | **1,338** / 1,542 | Comparative / Crystal |
| **ADDRSW** | 121 nt | SHAPE | **90** / 121 | Crystal 1Y26 (*V. vulnificus*) |
| **ASH1-E1** | 153 nt | DMS | **41** / 153 | Yeast ASH1 mRNA element |
| **ASH1-E2A** | 119 nt | DMS | **36** / 119 | Yeast ASH1 mRNA element |
| **CIDGMP** | 135 nt | SHAPE | **95** / 135 | Crystal 3IRW |
| **GLYCFN** | 198 nt | SHAPE | **167** / 198 | Crystal / Comparative |
| **HCV Domain 2**| 95 nt | SHAPE | **94** / 95 | NMR / Comparative |
| **RPS28B** | 53 nt | DMS | **9** / 53 | Yeast RPS28B element |

---

## 3. Verified Experimental Results

### Benchmark Summary (Real Wet-Lab Probing Data):

| Molecule | Length | SuperFold (Seq Only) | SuperFold (+SHAPE) | UltraFold (+SHAPE) | **DGRNA Gated (Sub-window Physics)** | **DGRNA Gated (GLOBAL Physics Sliced)** |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **16S rRNA** | 1,542 nt | 0.3522 | **0.7745** | 0.6916 | 0.3806 | **`0.4812` (+10.1%)** |
| **ADDRSW** | 121 nt | **1.0000** | **1.0000** | 0.9545 | **`1.0000`** | **`1.0000`** |
| **ASH1-E1** | 153 nt | 0.7229 | 0.6914 | 0.3529 | **`0.7126`** | **`0.7126`** |
| **ASH1-E2A** | 119 nt | 0.5660 | 0.6000 | 0.4074 | **`0.7170`** | **`0.7170`** |
| **CIDGMP** | 135 nt | 0.6897 | 0.7692 | **0.8148** | 0.6296 | 0.6296 |
| **GLYCFN** | 198 nt | 0.5349 | **0.7619** | 0.7356 | 0.4789 | 0.4789 |
| **HCV Domain 2**| 95 nt | 0.8679 | 0.8679 | **0.9091** | **`0.8727`** | **`0.8727`** |
| **RPS28B** | 53 nt | **1.0000** | **1.0000** | 0.9048 | **`0.9524`** | **`0.9524`** |
| **OVERALL MEAN F1**| — | **0.7167** | **0.8081** | **0.7213** | **`0.7180`** | **`0.7306`** |

---

## 4. Path Forward: The 3-Step Global Assembly Pipeline

```
Full Sequence + SHAPE Data
        │
        ├─► [1] SuperFold / EternaFold (+SHAPE) ──► Full-Length Global Base-Pair Map (Cached)
        │
        └─► [2] DGRNA / LLM (Out-of-the-Box)   ──► 320 nt Local Neural Contact Maps
                                                               │
                                                               ▼
                                                [3] Global Assembly & Decoder
                                            (Suppresses False Local Pairs via R_out)
                                                               │
                                                               ▼
                                                    Final 2D RNA Structure
```

### Execution Strategy:
1. **Cached Global Physics Pass**: Generate full-length base-pair probabilities using SuperFold/EternaFold with experimental SHAPE constraints.
2. **Local Neural Passes**: Run DGRNA (or any RNA language model) out-of-the-box on overlapping 320 nt windows.
3. **Global Assembly & Masking**: Assemble overlapping windows into a full-length contact map while using the global out-of-window partner vector ($R_{\text{out}}$) to suppress false local pairs inside tiles.
