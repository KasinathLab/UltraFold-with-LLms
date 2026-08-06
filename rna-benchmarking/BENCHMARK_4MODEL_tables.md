# Four-Model RNA Secondary-Structure Benchmark — Tables

Identical 20% stratified sample of ArchiveII + RNAStralign (n=8,224, seed 1016), scored vs **real ground-truth structures**. Each engine uses its valid one-structure decode (EternaFold MEA, RNAstructure MFE, RiNALMo greedy).

## Overall

| Model | n | micro-P | micro-R | micro-F1 | micro-MCC | macro-F1 |
|---|--:|--:|--:|--:|--:|--:|
| EternaFold (physics, MEA g=2) | 8223 | 0.563 | 0.507 | 0.533 | 0.534 | 0.619 |
| RNAstructure (physics, MFE) | 8223 | 0.415 | 0.452 | 0.433 | 0.433 | 0.548 |
| RiNALMo shipped (150/30, t=0.5) | 8223 | 0.858 | 0.445 | 0.586 | 0.617 | 0.739 |
| RiNALMo tuned (adaptive, t=0.1) | 8223 | 0.731 | 0.542 | 0.622 | 0.629 | 0.780 |

## EternaFold (physics, MEA g=2) — by tier

| Tier | n | P | R | F1 | MCC | macro-F1 |
|---|--:|--:|--:|--:|--:|--:|
| short | 4633 | 0.700 | 0.691 | 0.696 | 0.694 | 0.700 |
| medium | 1364 | 0.560 | 0.527 | 0.543 | 0.543 | 0.526 |
| long | 464 | 0.555 | 0.518 | 0.536 | 0.536 | 0.536 |
| xl | 1762 | 0.539 | 0.470 | 0.502 | 0.503 | 0.501 |

## RNAstructure (physics, MFE) — by tier

| Tier | n | P | R | F1 | MCC | macro-F1 |
|---|--:|--:|--:|--:|--:|--:|
| short | 4633 | 0.599 | 0.659 | 0.628 | 0.626 | 0.641 |
| medium | 1364 | 0.451 | 0.512 | 0.480 | 0.480 | 0.473 |
| long | 464 | 0.419 | 0.481 | 0.448 | 0.448 | 0.448 |
| xl | 1762 | 0.375 | 0.403 | 0.388 | 0.388 | 0.388 |

## RiNALMo shipped (150/30, t=0.5) — by tier

| Tier | n | P | R | F1 | MCC | macro-F1 |
|---|--:|--:|--:|--:|--:|--:|
| short | 4633 | 0.948 | 0.914 | 0.930 | 0.930 | 0.932 |
| medium | 1364 | 0.785 | 0.310 | 0.444 | 0.493 | 0.414 |
| long | 464 | 0.803 | 0.375 | 0.511 | 0.549 | 0.510 |
| xl | 1762 | 0.845 | 0.399 | 0.542 | 0.581 | 0.541 |

## RiNALMo tuned (adaptive, t=0.1) — by tier

| Tier | n | P | R | F1 | MCC | macro-F1 |
|---|--:|--:|--:|--:|--:|--:|
| short | 4633 | 0.934 | 0.937 | 0.935 | 0.935 | 0.939 |
| medium | 1364 | 0.647 | 0.534 | 0.585 | 0.587 | 0.582 |
| long | 464 | 0.666 | 0.468 | 0.550 | 0.558 | 0.549 |
| xl | 1762 | 0.708 | 0.486 | 0.576 | 0.587 | 0.576 |

## All models — micro-F1 by tier

| Tier | EternaFold (physics, MEA g=2) | RNAstructure (physics, MFE) | RiNALMo shipped (150/30, t=0.5) | RiNALMo tuned (adaptive, t=0.1) |
|---|--:|--:|--:|--:|
| short | 0.696 | 0.628 | 0.930 | 0.935 |
| medium | 0.543 | 0.480 | 0.444 | 0.585 |
| long | 0.536 | 0.448 | 0.511 | 0.550 |
| xl | 0.502 | 0.388 | 0.542 | 0.576 |

## All models — micro-F1 by family

| Family | n | EternaFold (physics, MEA g=2) | RNAstructure (physics, MFE) | RiNALMo shipped (150/30, t=0.5) | RiNALMo tuned (adaptive, t=0.1) | best |
|---|--:|--:|--:|--:|--:|---|
| 16S_rRNA | 2544 | 0.510 | 0.400 | 0.540 | 0.572 | RiNALMo |
| 5S_rRNA | 2541 | 0.650 | 0.584 | 0.912 | 0.918 | RiNALMo |
| tRNA | 1960 | 0.798 | 0.721 | 0.976 | 0.979 | RiNALMo |
| group_I_intron | 447 | 0.591 | 0.544 | 0.379 | 0.582 | EternaFold |
| SRP | 305 | 0.610 | 0.590 | 0.543 | 0.804 | RiNALMo |
| tmRNA | 219 | 0.212 | 0.209 | 0.107 | 0.336 | RiNALMo |
| RNaseP | 184 | 0.573 | 0.506 | 0.629 | 0.773 | RiNALMo |
| telomerase | 14 | 0.443 | 0.369 | 0.068 | 0.224 | EternaFold |
| 23S_rRNA | 7 | 0.619 | 0.548 | 0.586 | 0.652 | RiNALMo |
| group_II_intron | 2 | 0.546 | 0.458 | 0.281 | 0.368 | EternaFold |

## EternaFold MEA gamma: default vs F1-optimal

CONTRAfold ships gamma=6 (sensitivity-skewed); gamma=2 is the balanced F1-optimal operating point (research-peer audit vs Do 2006 / Wayment-Steele 2022). The 4-model tables above use gamma=2.

| Slice | g=6 P | g=6 R | g=6 F1 | g=2 P | g=2 R | g=2 F1 | dF1 |
|---|--:|--:|--:|--:|--:|--:|--:|
| OVERALL | 0.505 | 0.539 | 0.521 | 0.563 | 0.507 | 0.533 | +0.012 |
| short | 0.645 | 0.719 | 0.680 | 0.700 | 0.691 | 0.696 | +0.016 |
| medium | 0.502 | 0.557 | 0.528 | 0.560 | 0.527 | 0.543 | +0.015 |
| long | 0.499 | 0.560 | 0.528 | 0.555 | 0.518 | 0.536 | +0.008 |
| xl | 0.481 | 0.502 | 0.491 | 0.539 | 0.470 | 0.502 | +0.011 |

## RiNALMo shipped vs tuned: window + threshold

Shipped = 150/30 windows, tau=0.5. Tuned = per-tier adaptive window (medium=400, long/xl=200, short=full) + tau=0.1 (validation F1-optimum). Greedy valid-structure decode.

| Slice | shipped P | shipped R | shipped F1 | tuned P | tuned R | tuned F1 | dF1 |
|---|--:|--:|--:|--:|--:|--:|--:|
| OVERALL | 0.858 | 0.445 | 0.586 | 0.731 | 0.542 | 0.622 | +0.037 |
| short | 0.948 | 0.914 | 0.930 | 0.934 | 0.937 | 0.935 | +0.005 |
| medium | 0.785 | 0.310 | 0.444 | 0.647 | 0.534 | 0.585 | +0.141 |
| long | 0.803 | 0.375 | 0.511 | 0.666 | 0.468 | 0.550 | +0.039 |
| xl | 0.845 | 0.399 | 0.542 | 0.708 | 0.486 | 0.576 | +0.034 |
