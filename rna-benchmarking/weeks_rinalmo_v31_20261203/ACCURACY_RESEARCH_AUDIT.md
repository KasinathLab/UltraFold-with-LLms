# Accuracy research audit

## Evidence collected

- The queued DGRNA calibration jobs 30233479–30233481 were pending at the latest check on generic Blanca. The first job was waiting for an eligible A100, and the others depend on it.
- RNASSTR v2 reports 7,775,862 sequence–structure pairs from 4,079 Rfam families. Its structures are covariance-model projections and exclude pseudoknots. The collection includes viral source genomes. These labels require evidence tracking and the existing source eligibility and protected-panel screens before training. The number of usable, newly added families and examples is unmeasured. Source: https://pmc.ncbi.nlm.nih.gov/articles/PMC13674262/ and https://zenodo.org/records/21752928.
- Archive-NoFam was designed to assess generalization to unseen families. Its original screening does not establish independence from this project's later training releases. The dataset must be obtained and screened against all recorded training exposures before any blind test is locked. Source: https://rnajournal.cshlp.org/content/32/4/428.full.
- RNASSTR authors report nonuniform effects of expanded data across RNA families. More data alone is not evidence of an expected accuracy gain. Source: https://pmc.ncbi.nlm.nih.gov/articles/PMC13674262/.

## Pending

Acquire and inspect exact dataset versions; audit family and sequence overlap and provenance; construct screened splits; run matched baseline benchmarks; build and test alignment features; run the proposed matched training experiment. No new training or benchmark is claimed by this audit.

## RNASSTR v2 test exact-overlap preliminary audit

The official Zenodo v2 test.csv was downloaded from https://zenodo.org/records/21752928 to rnasstr_audit/test.csv. SHA-256 1069e62acbb826e7a5c0f5f14b014104391b2b28c63c66553b289ece8cc50a7f. It has 336,678 records in 636 Rfam families. Exact sequence comparison after uppercasing and T-to-U normalization found 2,666 test records matching the local Broader training release of 112,833 unique sequences. This checks neither similarity nor clans, other training exposures, labels, or viral provenance. It does not establish an independent benchmark.

Archive-NoFam contains 89 structures in 47 categories, including some structures that overlap public training sets. Source https://pmc.ncbi.nlm.nih.gov/articles/PMC12990807/. The publisher supplement endpoint returned HTTP 403. Europe PMC's supplementary archive contained figures but not the supplementary structure files. Acquisition and screening remain pending.

## Existing Broader split group audit

The local Broader training and validation files share zero recorded split_group values and zero recorded family_group values. This is a check of stored group identifiers, not an independent verification of sequence homology, family assignment, or clan completeness. A new blind panel still requires the full overlap and provenance screen.

## Coordinate-panel re-screen and benchmark readiness

The exact screen from the pinned lab v3.1 tools checked the 14 August-onward coordinate-review RNAs against 121,272 unique sequences from the local Broader train/validation and Strict train/validation/test files. Six candidates had containment matches and none had exact whole-sequence matches. The remaining eight passed the exhaustive forward 80% identity and 80% bilateral coverage search, with 295,473 length-feasible comparisons and zero undecided alignments. The receipt is `coordinate_similarity_reaudit.json`. This re-screen covers those five release files. It does not certify the full exposure registry or family and clan independence.

The August cohort started with only one nested control, so the resulting panel can contain at most one. The existing expanded 2022–2026 long coordinate audit also found zero whole-chain nested controls. That prevents measuring long-RNA false-call rates on those cohorts. Archive-NoFam reference files are still unavailable from the publisher endpoint and Europe PMC mirror.

The existing 299-RNA diagnostic provides a matched reference using 269 paired references and 109 pseudoknot-positive references. These are saved RNA-macro scores on previously inspected data.

| Model | Whole-structure F1 on paired references | Verified pseudoknot F1 | False calls |
|---|---:|---:|---:|
| RiNALMo with prune and rescue | 0.6996 | 0.1002 | 4.74% |
| DGRNA with prune and rescue | 0.6943 | 0.0461 | 3.16% |
| Direct RNAstructure | 0.6852 | 0.0000 | 0.00% |

See `pk_fresh_3d_v1/RESULTS.json`, `pk_dgrna_locked_v1/RESULTS.json`, and `pk_physics_control_v1/RESULTS.json`. The new blind benchmark and four training arms remain unverified.
