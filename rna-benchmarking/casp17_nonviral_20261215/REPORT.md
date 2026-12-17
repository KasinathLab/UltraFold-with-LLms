# CASP17 secondary-structure comparison

ODYSSEUS ran the frozen Broader epoch-3 RiNALMo and DGRNA checkpoints on three single-chain, 100-nt RNA design targets with public experimental references and rank-one Nucleo Frozen submissions. The results use exact base pairs and count a verified pseudoknot pair only if its correct crossing partner is also predicted.

| Target | PDB | Nucleo Frozen pair F1 | RiNALMo pair F1 | DGRNA pair F1 | Nucleo verified PK pairs | RiNALMo verified PK pairs | DGRNA verified PK pairs |
|---|---|---:|---:|---:|---:|---:|---:|
| R2304 | 11EH | 0.784 | 0.794 | 0.812 | 15/18 | 0/18 | 0/18 |
| R2306 | 10ZU | 0.907 | 0.857 | 0.857 | 19/19 | 0/19 | 0/19 |
| R2307 | 10ZT | 0.919 | 0.892 | 0.892 | 0/21 | 0/21 | 0/21 |
| Mean pair F1 / pooled recovered pairs | | **0.870** | **0.848** | **0.854** | **34/58** | **0/58** | **0/58** |

Mean verified pseudoknot F1 was 0.581 for Nucleo Frozen and 0.000 for both Spyder-Fold models. Both Spyder-Fold models matched 44 of the 58 individual reference pairs involved in crossings, but their predicted structures contained no crossing pair. On these three targets, the locked prune-and-rescue decoder returned the same pairs as greedy for both models. The panel contains only pseudoknot-positive references, so it supplies no RNA-level false-call estimate.

Both Spyder-Fold models used sequence-derived RNet profiles and RNet-guided RNAstructure probabilities. The official Nucleo Frozen entry could use alignment and template inputs. FR3D commit `9c04c55d19e6800022ec0932d6373a7fc22c593c` annotated the experimental and Nucleo coordinates with the same method. The CASP sequence matched the observed reference flanks, with four positions skipped at the scaffold connection. Each target retained 96 scorable positions. Scoring used intrachain AU, CG and GU cis Watson–Crick pairs with a minimum separation of four nucleotides. This is a secondary-structure comparison on three related designs, separate from the official CASP17 3D leaderboard.

The panel has zero exact, containment or 80% identity and bilateral coverage hits against 195,036 unique sequences from the five local supervised and historical collections in the receipt. Foundation-model and RNet pretraining exposure remain unknown. See [screen receipt](panel.json), [per-target scores and pairs](scores.json), and [evaluation code](compare.py).

[Official CASP17 RNA target list](https://predictioncenter.org/casp17/targetlist.cgi?view=rna) · [Official Nucleo submissions](https://predictioncenter.org/download_area/CASP17/predictions/RNA/) · [Nucleo methods and CASP entries](https://daslab.stanford.edu/assets/pdfs/Nucleo.pdf#page=4)
