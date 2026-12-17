# RiNALMo pseudoknot decoder confirmation

Keep greedy decoding at 0.50 as the default. The locked alternative used the same checkpoint, maximum-weight matching through 600 nt, greedy decoding for longer RNAs, and a threshold of 0.45. The alternative met the preset F1 rule, but its verified pseudoknot F1 improvement was 0.0011 with a paired 95% interval of −0.0087 to +0.0090. The rate of any predicted crossing on RNAs without a reference crossing increased from 18.8% to 21.1%.

Decision **PASS** on 2818 Broader validation RNAs. The two halves were separated by split group.

| Configuration | Whole F1 | Verified pseudoknot F1 | Historical crossing F1 |
|---|---:|---:|---:|
| Fixed baseline | 0.6881 | 0.0629 | 0.0841 |
| Locked candidate | 0.6859 | 0.0640 | 0.0863 |

The candidate was selected on calibration using a 0.01 whole-structure F1 budget. The confirmation JSON includes paired intervals, length tiers, and example pairs. The validation panel has no reference pseudoknots above 600 nt.

## Where the original decoder missed crossing pairs

3290 pair instances lacked the correct crossing partner in the final structure. 1758 were below the 0.50 cutoff, 90 lost an endpoint conflict, and 1442 were emitted without any correct crossing partner. 1750 of the cutoff misses were already below the bottom of the threshold grid (0.35). For 745 missed pairs, the head score was at least 0.50 and the fused score fell below 0.50.

## Frozen transfer results

| Model | Panel | Configuration | Structure F1 | Verified pseudoknot F1 | Historical crossing F1 |
|---|---|---|---:|---:|---:|
| RiNALMo | T1 | baseline | 0.5786 | 0.1010 | 0.1216 |
| RiNALMo | T2 | baseline | 0.6861 | 0.0000 | 0.0000 |
| RiNALMo | Weeks21_measured | baseline | 0.9077 | 0.1960 | 0.2224 |
| RiNALMo | T1 | candidate | 0.5802 | 0.1014 | 0.1208 |
| RiNALMo | T2 | candidate | 0.6861 | 0.0000 | 0.0000 |
| RiNALMo | Weeks21_measured | candidate | 0.9061 | 0.1960 | 0.2214 |
| SuperFold measured SHAPE | Weeks21_measured | Reference | 0.8241 | 0.0000 | 0.0000 |
| Strict RiNALMo output_after_training | Weeks21_measured | Reference | 0.9039 | 0.1952 | 0.2134 |
| Strict RiNALMo output_during_training | Weeks21_measured | Reference | 0.8339 | 0.3804 | 0.4093 |
| Direct RNAstructure | Weeks21_measured | Reference | 0.8518 | 0.0000 | 0.0000 |
| DGRNA | T1 | baseline | 0.5780 | 0.0745 | 0.0936 |
| DGRNA | T2 | baseline | 0.6854 | 0.0000 | 0.0000 |
| DGRNA | T1 | candidate | 0.5793 | 0.0772 | 0.0909 |
| DGRNA | T2 | candidate | 0.6845 | 0.0000 | 0.0000 |

T1 and T2 structure F1 summarizes RNAs with scored reference pairs. Weeks uses measured SHAPE and was previously inspected. The RiNALMo transfer JSON includes the direct physics baseline.

Both models used the same T1 rows after excluding 10 unscorable rows, 9 with unsupported bases, and 1 with a viral annotation. The paired T1 scores use 134 RNAs, including 39 with reference crossings. SuperFold uses the matched native policy that treats valid negative SHAPE reactivities as missing.

## Implications

The higher-pseudoknot RiNALMo checkpoint trained with output physics reached 0.2234 verified pseudoknot F1 on calibration with matching at 0.65. Its overall F1 was 0.6578, compared with the baseline's 0.6965, and it predicted crossings on 65.0% of reference-negative RNAs. It exceeded the permitted structure F1 loss.

Two confirmation examples are in the JSON. The alternative improved verified pseudoknot F1 by 0.444 on one RNA and reduced it by 0.750 on another. The per-RNA archive includes the predicted pairs and diagnostics for both configurations.

Prioritize a frozen fusion ablation on validation. Test whether the output physics term suppresses pairs whose head scores are high, and measure false crossings alongside recovery. If the scores still miss the correct pairs, scope a training comparison with stronger pseudoknot labels.
