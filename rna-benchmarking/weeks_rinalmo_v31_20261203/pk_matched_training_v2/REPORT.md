# Matched RiNALMo crossing-specific continuation

Both runs used the same epoch-3 checkpoint, 12,288 training RNAs, deterministic order, and fixed greedy decoding with full output physics. The crossing arm added a positive crossing-pair term and a hard-negative crossing term on probing-guided annotations. Calibration used 3,124 validation RNAs. The false-call rate counts reference-negative RNAs with at least one predicted crossing.

| Run | Step | Structure F1 | Verified pseudoknot F1 | False calls |
|---|---:|---:|---:|---:|
| frozen | 0 | 0.6965 | 0.0522 | 17.41% |
| control | 4096 | 0.7007 | 0.0431 | 14.86% |
| control | 8192 | 0.7016 | 0.0479 | 15.03% |
| control | 12288 | 0.6989 | 0.0479 | 16.51% |
| crossing | 4096 | 0.6997 | 0.0719 | 7.74% |
| crossing | 8192 | 0.6989 | 0.0811 | 7.67% |
| crossing | 12288 | 0.6962 | 0.0908 | 8.22% |

Locked crossing at step 8192.

## Confirmation

| Run | Step | Structure F1 | Verified pseudoknot F1 | False calls |
|---|---:|---:|---:|---:|
| frozen | 0 | 0.6881 | 0.0629 | 18.84% |
| crossing | 8192 | 0.6894 | 0.0967 | 5.88% |

Decision **PASS**. The split-group bootstrap intervals are in confirmation.json.

The paired 95% intervals were −0.0020 to +0.0046 for structure F1, +0.0053 to +0.0662 for verified pseudoknot F1, and −14.70 to −11.31 percentage points for false calls. The structure F1 point estimate improved by 0.0013, with an interval that includes zero.

## Frozen transfer

### T1

| Run | Step | Structure F1 | Verified pseudoknot F1 | False calls |
|---|---:|---:|---:|---:|
| frozen | 0 | 0.5786 | 0.1010 | 8.17% |
| trained | 8192 | 0.5768 | 0.0902 | 6.73% |

### T2

| Run | Step | Structure F1 | Verified pseudoknot F1 | False calls |
|---|---:|---:|---:|---:|
| frozen | 0 | 0.6861 | 0.0000 | 0.00% |
| trained | 8192 | 0.6848 | 0.0000 | 0.00% |

### Weeks21_measured

| Run | Step | Structure F1 | Verified pseudoknot F1 | False calls |
|---|---:|---:|---:|---:|
| frozen | 0 | 0.9077 | 0.1960 | 9.09% |
| trained | 8192 | 0.9053 | 0.1960 | 0.00% |

The settings were locked on calibration. Transfer panels were previously inspected.

T1 used 134 scored RNAs with reference pairs for structure F1. Its false-call rate includes all scorable reference-negative RNAs. The fixed screen excluded ten unscorable rows, nine with unsupported bases, and one with a viral annotation.

The false-call reduction transferred to T1 and measured Weeks SHAPE. All-three improvement was limited to Broader validation. On measured Weeks the trained checkpoint scored 0.9053 overall F1 against the matched SuperFold reference of 0.8241. It recovered the same verified pseudoknots as the original RiNALMo checkpoint and reduced false crossings from one RNA to zero among the 11 reference-negative RNAs. The result remains descriptive because the Weeks panel was previously inspected.

Keep the original checkpoint as the default. Retain the 8,192-step crossing-loss checkpoint for a higher-specificity comparison. The auxiliary labels were probing-guided structure models, with 821 of the 823 selected pseudoknot examples in the short tier.

[Confirmation metrics](confirmation.json) · [Transfer scores](transfer.json) · [Per-RNA results](per_rna_results.tar.gz)
