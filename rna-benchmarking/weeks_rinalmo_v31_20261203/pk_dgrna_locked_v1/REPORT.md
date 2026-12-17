# DGRNA — locked prune/rescue transfer

Both decoders use the same DGRNA epoch-3 checkpoint, binary neural RNet SHAPE, and unchanged numeric RNet-guided RNAstructure probabilities. RiNALMo's decoder settings were applied without calibration. These panels were previously inspected.

## pk_fresh_3d_v1

| Decoder | Paired structure F1 | Verified PK F1 | False calls |
|---|---:|---:|---:|
| DGRNA original | 0.6935 | 0.0234 | 5.79% |
| DGRNA prune + rescue | 0.6943 | 0.0461 | 3.16% |

## pk_long_filter_blind_v1

| Decoder | Paired structure F1 | Verified PK F1 | False calls |
|---|---:|---:|---:|
| DGRNA original | 0.5083 | 0.0021 | — |
| DGRNA prune + rescue | 0.5138 | 0.0042 | — |

