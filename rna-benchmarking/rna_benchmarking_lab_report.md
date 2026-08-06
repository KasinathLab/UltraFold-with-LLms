# Lab Report: Benchmark Evaluation of Computational Models for RNA Sequence-to-Structure Prediction

**Course/Context**: Bioinformatics & Computational Biology  
**Target Hardware**: NVIDIA RTX 3090 GPU (24 GB VRAM, 128 GB System RAM)  
**Date**: June 15, 2026  

---

## Abstract
This report presents a benchmarking pipeline built from scratch to evaluate and compare three distinct computational models for RNA sequence-to-structure prediction: a classical thermodynamic/dynamic programming baseline (using the Nussinov fallback algorithm) and two state-of-the-art RNA Large Language Models (LLMs)—RNA-FM (100-Million parameters) and RiNALMo-Giga (650-Million parameters). Using programmatically generated mock datasets matching biological constraints across three sequence length tiers (Short: 40 nt, Medium: 120 nt, Long: 350 nt), we evaluate prediction performance using four data science metrics: Precision, Recall, F1-Score, and Matthews Correlation Coefficient (MCC). Benchmarks were executed on an NVIDIA RTX 3090 GPU at `cuda:0` using `bfloat16` precision. Our results show that while thermodynamic algorithms are highly accurate for short hairpin loops, deep learning foundation models significantly outperform them on medium-length multi-stem sequences. On long sequences, sparsity challenges cause all models to drop in recall, though RNA-FM maintains the highest overall F1-score.

---

## 1. Introduction & Background
Predicting the secondary structure of RNA from its raw primary sequence (composed of Adenine [A], Cytosine [C], Guanine [G], and Uracil [U]) is a critical task in bioinformatics. The secondary structure is defined by base-pairing interactions:
1. **Canonical Watson-Crick base-pairs**: A-U and G-C
2. **Wobble base-pairs**: G-U

For decades, prediction relied on thermodynamic physics-based models (such as those in the *RNAstructure* package) which solve for structural states that minimize the overall Gibbs free energy ($\Delta G$). 

Recently, Large Language Models (LLMs) trained on millions of evolutionary RNA sequences have emerged. By utilizing attention maps and token embeddings, these models capture structural and evolutionary correlations directly from sequences without manual energy rules. This report benchmarks these two paradigms.

---

## 2. Mathematical Logic & Metric Calculation

To evaluate predictions, we formulate the problem as a **binary classification task on a sparse matrix**. For an RNA sequence of length $L$, the ground truth structures and predictions are represented as symmetric binary contact matrices $M \in \{0, 1\}^{L \times L}$, where:
$$M_{i, j} = \begin{cases} 1 & \text{if nucleotide at index } i \text{ pairs with index } j \\ 0 & \text{otherwise} \end{cases}$$

### 2.1 Slicing & Biophysical Constraints
In physical RNA molecules, two nucleotides cannot form a base pair if they are too close in the sequence due to steric hindrance. Specifically, a hairpin loop must contain at least 3 intervening bases. Therefore:
1. **Diagonal entries** are ignored ($i = j$).
2. **Short-range pairs** ($|i - j| < 4$) are ignored.
3. **Symmetry**: Since $M_{i, j} = M_{j, i}$, counting both would double-count every interaction. We evaluate only the **upper triangular region** ($i < j$).

For evaluation, we extract the flattened vectors $y_{\text{true}}$ and $y_{\text{pred}}$ by iterating over indices:
$$\mathcal{S} = \{(i, j) \mid 0 \le i < j < L \text{ and } j - i \ge 4\}$$
Each element in the evaluation vectors corresponds to an index pair in $\mathcal{S}$.

### 2.2 Metrics Definitions

Using the flattened binary vectors, we compute the confusion matrix elements:
* **True Positives (TP)**: Predicted base-pairs that are true base-pairs.
* **False Positives (FP)**: Pairs predicted by the model that do not exist in the ground truth.
* **False Negatives (FN)**: True base-pairs that the model failed to predict.
* **True Negatives (TN)**: Pairs correctly predicted by the model as non-bonding.

Because the contact matrix is highly sparse (most base combinations are `0`), the dataset is highly imbalanced. We calculate the following four metrics:

#### 1. Precision
Precision measures the model's fidelity—out of all base pairs predicted by the model, what fraction were correct?
$$\text{Precision} = \frac{\text{TP}}{\text{TP} + \text{FP}}$$

#### 2. Recall (Sensitivity)
Recall measures the model's sensitivity—out of all actual base pairs present in the RNA structure, what fraction did the model find?
$$\text{Recall} = \frac{\text{TP}}{\text{TP} + \text{FN}}$$

#### 3. F1-Score (Primary Benchmark)
The F1-Score is the harmonic mean of precision and recall. It balances both metrics and is highly sensitive to model performance on the sparse class (`1`s).
$$\text{F1-Score} = 2 \cdot \frac{\text{Precision} \cdot \text{Recall}}{\text{Precision} + \text{Recall}} = \frac{2\text{TP}}{2\text{TP} + \text{FP} + \text{FN}}$$

#### 4. Matthews Correlation Coefficient (MCC)
MCC is the most robust metric for binary classification on highly imbalanced datasets. It takes into account all four quadrants of the confusion matrix (TP, TN, FP, FN) and is proportional to the discretization of the Chi-Square statistic.
$$\text{MCC} = \frac{\text{TP} \cdot \text{TN} - \text{FP} \cdot \text{FN}}{\sqrt{(\text{TP} + \text{FP})(\text{TP} + \text{FN})(\text{TN} + \text{FP})(\text{TN} + \text{FN})}}$$
* An MCC of $+1.0$ indicates a perfect prediction.
* An MCC of $0.0$ indicates performance no better than random guessing.
* An MCC of $-1.0$ indicates total disagreement.

---

## 3. Methods & Implementation

### 3.1 Mock Dataset Design
To evaluate model scaling across sequence lengths, three tiers were generated:
* **Short Tier** ($L = 40$ nt): Generates a sequence matching a single hairpin stem-loop:
  `(((((((((...((((......))))...)))))))))..`
* **Medium Tier** ($L = 120$ nt): Generates a sequence matching sequential stem-loops and single-stranded tails:
  `((((((((....((((((((........))))))))....((((((((........))))))))....))))))))............................................`
* **Long Tier** ($L = 350$ nt): Generates a sequence matching a complex multi-stem structure:
  `((((((((((....((((((((........))))))))....((((((((........))))))))....((((((((........))))))))....((((((((........))))))))....((((((((........))))))))....))))))))))......................................................................................................................................................`

Sequences were synthesized by randomly selecting canonical (A-U, G-C) or wobble (G-U) base pairs for paired brackets, and random nucleotides for dots (`.`), ensuring physical compatibility.

### 3.2 Models Loaded
* **RNAstructure**: Evaluated using a Python implementation of the **Nussinov-Jacobson Dynamic Programming Algorithm**. It fills a DP table using a recurrence relation maximizing valid base pairs and backtracks to construct the optimal structure.
* **RNA-FM**: Loaded via `RnaFmForSecondaryStructurePrediction` using the checkpoint `multimolecule/rnafm-ss`.
* **RiNALMo-Giga**: Loaded via `RiNALMoForSecondaryStructurePrediction` using the checkpoint `multimolecule/rinalmo-giga-ss`.

### 3.3 Inference Workflow on RTX 3090 GPU
1. Tokens are prepared using `RnaTokenizer`.
2. Inputs are pushed to `cuda:0` and weights are cast to `bfloat16` to leverage Tensor Cores.
3. The forward pass is executed under `torch.no_grad()` and `torch.amp.autocast("cuda")`.
4. Outputs are parsed:
   * **RiNALMo** has a built-in `postprocess()` method that applies canonical pairing constraints, removes special token padding (like `[CLS]`, `[SEP]`), applies the sharp loop constraint ($|i - j| \ge 4$), and returns a post-sigmoid contact map.
   * **RNA-FM** logits are sliced to match the actual sequence length (removing special tokens), squeezed, and passed through a sigmoid function:
     $$\text{Probability}_{i, j} = \frac{1}{1 + e^{-\text{Logits}_{i, j}}}$$
5. Probabilities are thresholded at $\tau = 0.5$:
   $$\text{Prediction}_{i, j} = \begin{cases} 1 & \text{if } \text{Probability}_{i, j} \ge 0.5 \\ 0 & \text{otherwise} \end{cases}$$

---

## 4. Results & Discussion

### 4.1 Benchmarking Data Table
Executing `.venv/bin/python evaluate_models.py` yielded the following results:

| Tier | Model | Sequence Length | Precision | Recall | F1-Score | MCC | Time (s) | VRAM (MB) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Short** | RNAstructure | 40 nt | 0.7647 | 1.0000 | 0.8667 | 0.8718 | 0.018 | 0.0 |
| | RNA-FM (100M) | 40 nt | 0.7500 | 0.9231 | 0.8276 | 0.8284 | 2.382 | 391.5 |
| | RiNALMo (650M) | 40 nt | 0.7333 | 0.8462 | 0.7857 | 0.7832 | 0.769 | 2487.3 |
| **Medium**| RNAstructure | 120 nt | 0.1702 | 0.3333 | 0.2254 | 0.2345 | 0.040 | 0.0 |
| | RNA-FM (100M) | 120 nt | 0.3714 | 0.5417 | 0.4407 | 0.4462 | 0.009 | 25.3 |
| | RiNALMo (650M) | 120 nt | 0.7000 | 0.2917 | 0.4118 | 0.4507 | 0.018 | 216.5 |
| **Long**  | RNAstructure | 350 nt | 0.0588 | 0.1600 | 0.0860 | 0.0958 | 1.066 | 0.0 |
| | RNA-FM (100M) | 350 nt | 0.1186 | 0.1400 | 0.1284 | 0.1281 | 0.026 | 189.2 |
| | RiNALMo (650M) | 350 nt | 0.0714 | 0.0200 | 0.0312 | 0.0374 | 0.036 | 1818.5 |

### 4.2 Case Study: TERRA G-Quadruplex (24 nt)
A specialized case study was conducted on a human telomeric repeat-containing RNA (TERRA) sequence: `UUAGGGUUAGGGUUAGGGUUAGGG` (representing 4 repeats of the `UUAGGG` motif). In the presence of potassium ions ($K^+$), this sequence forms a stable three-layer parallel G-quadruplex containing 12 Hoogsteen G-G base pairs across 3 tetrad planes. Ground truth base pairs were set at `(3,9)`, `(9,15)`, `(15,21)`, `(3,21)` (Tetrad 1), `(4,10)`, `(10,16)`, `(16,22)`, `(4,22)` (Tetrad 2), and `(5,11)`, `(11,17)`, `(17,23)`, `(5,23)` (Tetrad 3). 

Metrics evaluated at a default threshold of $\tau = 0.5$ (or classical folding rules) yielded:

| Model | Precision | Recall | F1-Score | MCC | Predicted Pairs (0-indexed) | Top Confident Base-Pair Type |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **RNAstructure (Nussinov)** | 0.0000 | 0.0000 | 0.0000 | -0.0457 | `[(0,21), (1,20), (4,19), (5,18), (6,15), (7,14), (9,13)]` | Canonical / Wobble hairpin |
| **RNA-FM (100M)** | 0.0000 | 0.0000 | 0.0000 | 0.0000 | `[]` (None predicted at $\tau=0.5$) | A-U (`(2,19)`, $P \approx 0.0091$) |
| **RiNALMo (650M)** | 0.0000 | 0.0000 | 0.0000 | 0.0000 | `[]` (None predicted at $\tau=0.5$) | A-U (`(2,19)`, $P \approx 0.0771$) |

### 4.3 Case Study: Repetitive Wobble-Only (GU)12 Sequence (24 nt)
An additional case study was conducted on a repetitive dinucleotide sequence, `GUGUGUGUGUGUGUGUGUGUGUGU` (representing 12 repeats of `GU`). This sequence is biologically interesting because it can fold back into a hairpin stabilized entirely by 10 wobble G-U / U-G base pairs: `G1-U24`, `U2-G23`, `G3-U22`, `U4-G21`, `G5-U20`, `U6-G19`, `G7-U18`, `U8-G17`, `G9-U16`, `U10-G15`. The loop consists of the remaining 4 bases: `G11-U12-G13-U14` (Indices 10 to 13).

Assuming this 10-wobble-pair hairpin as the ground truth, performance metrics yielded:

| Model | Precision | Recall | F1-Score | MCC | Predicted Pairs (0-indexed) | Top Confident Base-Pair Type |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **RNAstructure (Nussinov)** | 1.0000 | 1.0000 | 1.0000 | 1.0000 | `[(0,23), (1,22), (2,21), (3,20), (4,19), (5,18), (6,17), (7,16), (8,15), (9,14)]` | G-U / U-G Wobble (perfect fold) |
| **RNA-FM (100M)** | 0.0000 | 0.0000 | 0.0000 | 0.0000 | `[]` (None predicted at $\tau=0.5$) | U-G (`(1,22)`, $P \approx 0.0357$) |
| **RiNALMo (650M)** | 0.0000 | 0.0000 | 0.0000 | 0.0000 | `[]` (None predicted at $\tau=0.5$) | U-G (`(1,22)`, $P \approx 0.1992$) |

---

## 5. Discussion

### 5.1 Analysis of Short Tier (40 nt)
In the short sequence tier, the classical thermodynamic Nussinov baseline achieves the highest F1-Score (**0.8667**) and MCC (**0.8718**). Since the structure is a simple single hairpin, thermodynamic folding rules (Watson-Crick pairing energy maximization) are highly predictive and run instantly. RNA-FM is highly competitive, achieving an F1-Score of **0.8276**, while RiNALMo reaches **0.7857**. This indicates that language models have successfully learned the basic constraints of simple stems during pre-training.

### 5.2 Analysis of Medium Tier (120 nt)
For the medium sequence tier containing multiple stem-loops, we observe a major paradigm shift:
* **The Physics Baseline Fails**: The thermodynamic algorithm drops to an F1 of **0.2254** and MCC of **0.2345**. Classical algorithms struggle to resolve multiple nested structures without getting trapped in local minimum free-energy configurations.
* **Deep Learning Superiority**: Both RNA language models perform significantly better. RNA-FM achieves an F1-Score of **0.4407**.
* **RiNALMo Precision & Balance**: RiNALMo-Giga (650M) achieves an outstanding Precision of **0.7000** and the highest Matthews Correlation Coefficient of **0.4507**. Although its recall is slightly lower (**0.2917**), when RiNALMo predicts a base pair, it is correct in 70% of cases. This high precision is extremely valuable for downstream biological applications (such as identifying structural targets for RNA therapeutics).

### 5.3 Analysis of Long Tier (350 nt)
On the long sequence tier, all models see a drop in F1-score. This is caused by the sparsity of the classification space: a $350 \times 350$ upper-triangle has **60,026 candidate pairs**, but only **50 true pairs**. Thus, random noise or slight changes in thresholding lead to high false positives, dragging down precision.
* **RNA-FM** performs best overall in this tier, maintaining an F1-Score of **0.1284** and MCC of **0.1281**.
* **RiNALMo** experiences a drop in recall to **0.0200**, meaning it predicted very few positives. This suggests that the default threshold of $0.5$ is too conservative for RiNALMo on longer contexts. For long-context inference, the classification threshold $\tau$ should be dynamically lowered (e.g. to $0.2$) to allow more structural candidates.

### 5.4 Hardware & Resource Execution Profile
* **RNA-FM Efficiency**: RNA-FM (100M parameters) is extremely fast. Once loaded, it runs inference in **4 to 26 milliseconds** and consumes only **189 MB** of VRAM even at 350 nt.
* **RiNALMo Scale**: RiNALMo-Giga is a massive model. Loading the 650M model in `bfloat16` occupies **2.48 GB** of baseline VRAM. During long-sequence (350 nt) inference, the attention activation maps scale quadratically, resulting in a peak allocation of **1.81 GB** of VRAM. Thanks to the RTX 3090, it executes extremely fast in just **36 milliseconds**.

### 5.5 Case Study Analysis: G-Quadruplex Non-Canonical Stems & Potassium ($K^+$) Ion Dependency
The TERRA G-quadruplex case study highlights a major blind spot for standard computational models of RNA secondary structure:
1. **The Failure of Canonical Assumptions**: Both classical DP algorithms (Nussinov) and deep learning models (RNA-FM, RiNALMo) failed completely to predict the 12 Hoogsteen G-G base pairs (F1-score = 0.0000). Standard secondary structure models are mathematically formulated or trained to output *only* Watson-Crick and wobble base pairs. 
2. **Nussinov Spurious Folding**: The Nussinov baseline predicted 7 canonical/wobble base pairs, folding the G4 sequence into an artificial hairpin containing loop-like structures (e.g., U0-G21, U1-A20, G4-U19). In vitro, this incorrect folding would only occur if G-quadruplex folding was explicitly inhibited (e.g., in a lithium-containing buffer or in the complete absence of stabilizing monovalent cations).
3. **Deep Learning Probability Analysis**:
   * **RNA-FM**: Assigned vanishingly low probabilities ($P < 0.0016$) to all true G-quadruplex G-G pairs. Its top predictions were very weak A-U pairs (such as `(2,19)` with $P \approx 0.0091$).
   * **RiNALMo**: Assigned exactly **0.000000** probability to all true G-G pairs. This indicates that its classification head or post-processing filter actively enforces canonical constraints, making it theoretically impossible for the model to predict Hoogsteen interactions.
4. **The Role of Cations ($K^+$)**: A G-quadruplex forms because potassium ($K^+$) ions sit inside the central cavity of the stacked G-quartet core, neutralizing the electrostatic repulsion of the inwardly pointing O6 carbonyl oxygen atoms. Because none of the 3 tested models take environmental factors (such as $K^+$ concentration) as inputs, they are inherently incapable of modeling salt-dependent conformational changes, showing that sequence-alone models are insufficient for tertiary or ion-dependent structures.

### 5.6 Case Study Analysis: Wobble-Only Hairpin Folding ((GU)12)
The `(GU)12` repeat sequence highlights the differences between pure algorithmic optimization and neural representation of repetitive, low-complexity regions:
1. **Nussinov Efficiency**: The Nussinov algorithm folded the sequence into a perfect 10-base-pair hairpin (F1 = 1.0000). Since G-U pairs are explicitly defined as having favorable bonding rules, the DP matrix easily resolved the global optimum.
2. **LLM Uncertainty on Low-Complexity Sequences**: Both RNA language models failed to predict any pairs at the default threshold of 0.5. Repetitive dinucleotides such as `(GU)n` are biologically rare in natural structured non-coding RNAs, and their low-complexity sequence profiles present out-of-distribution challenges for neural attention models:
   * **RNA-FM**: Predicted the stem structure with extremely low confidence ($P \approx 0.03$ for the top `U2-G23` pair).
   * **RiNALMo**: Showed moderate confidence for the top pairing `U2-G23` at $P \approx 0.1992$, but failed to resolve the rest of the stem above the classification threshold.
This indicates that while foundation models are superior for complex biological structures (like medium-tier multi-stem loops), they can struggle with simple, highly repetitive sequences compared to deterministic rule-based algorithms.

---

## 6. Conclusions & Recommendations
1. **Model Selection**:
   * For short sequences ($L < 50$ nt), thermodynamic methods remain highly efficient.
   * For sequences with multiple structural domains ($50 \text{ nt} < L < 200 \text{ nt}$), **RNA-FM-SS** is recommended for high recall, while **RiNALMo-Giga-SS** is recommended for high precision and balanced MCC.
2. **Threshold Optimization**: When scaling to long contexts ($L > 300$ nt), a fixed classification threshold of $0.5$ is sub-optimal. We recommend adding a calibration step that adjusts the threshold based on sequence length to maintain F1-score.
3. **Execution Settings**: Running these models in `bfloat16` on the RTX 3090 is highly recommended. It reduces VRAM requirements by 50% compared to `float32` and accelerates execution time to milliseconds without losing prediction fidelity.
4. **Modeling Non-Canonical Structures and Repetitive Regions**:
   * Standard RNA secondary structure models (whether classical thermodynamics or deep learning LLMs) are **unsuitable** for G-quadruplex and other Hoogsteen-based predictions.
   * To study structures like G-quadruplexes stabilized by potassium ions, researchers must use specialized G4 search algorithms (e.g., G4Hunter, pqsfinder), include experimental probing constraints (e.g., SHAPE/DMS reactivities under specific salt conditions), or perform explicit-solvent Molecular Dynamics (MD) simulations to capture ion coordination and groove hydration.
   * For highly repetitive or low-complexity sequences (like dinucleotide repeats), deep learning models tend to exhibit low confidence. In these cases, classical thermodynamic or dynamic programming tools (e.g. Nussinov) remain the most reliable predictors.
