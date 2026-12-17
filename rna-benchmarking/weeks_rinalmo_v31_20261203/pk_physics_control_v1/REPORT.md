# Matched direct-physics controls

Greedy decoding at 0.50, minimum pair separation 4. All methods use identical RNet inputs, RNAstructure matrices and observed-position masks. These panels were already inspected.

## Screened 3D extras

| Method | Structure F1 | Verified pseudoknot F1 | False calls |
|---|---:|---:|---:|
| Direct RNAstructure | 0.6852 | 0.0000 | 0.00% |
| Original RiNALMo | 0.6984 | 0.0484 | 8.42% |
| Prune + rescue | 0.6996 | 0.1002 | 4.74% |

## Long 3D positives

| Method | Structure F1 | Verified pseudoknot F1 | False calls |
|---|---:|---:|---:|
| Direct RNAstructure | 0.4241 | 0.0000 | — |
| Prune + rescue | 0.6040 | 0.0658 | — |

Structure F1 uses RNAs with scored reference pairs. The long positive-only panel cannot measure RNA-level false calls. Group bootstrap intervals are in RESULTS.json.
RNAstructure's native ensemble contains nested structures, while its marginal probabilities can still assign support to pairs that cross when decoded together.
