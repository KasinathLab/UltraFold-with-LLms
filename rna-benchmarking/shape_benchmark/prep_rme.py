#!/usr/bin/env python3
"""Stage-1 data prep: LEAKAGE-FREE, NON-CIRCULAR RME molecules (lulab/RME) -> our benchmark format.

REACTIVITY SOURCE (fixed after a bug): use the RAW reactivity, NOT the .prob files.
  .prob = RME's posterior P(PAIRED) computed USING the reference structure -> inverted sense AND circular.
  SHAPE raw  : dat/data/SHAPE.test.data                        (cols: RNA Index Reactivity Base; proper 0..2+ scale)
  DMS  raw   : processing-data/DMSseq/DMSseq.test.data.normed  (structure-blind normalization; negatives clamped to 0)
Reference structures (.ct) are accepted crystal/comparative, not from the probing -> non-circular.

Per molecule -> shape_benchmark/data/<NAME>/: <NAME>.fasta  <NAME>.shape  <NAME>.map  gold.json
Built-in SENSE CHECK: prints paired-vs-unpaired mean reactivity and REFUSES to write if inverted.
"""
import json
import os

RME = "/mnt/work_1/vemu9934/_tmp/claude-1003/-mnt-work-1-vemu9934/73ef151e-fbc0-4056-b97e-1ad2f19d81d7/scratchpad/RME/example"
HERE = os.path.dirname(os.path.abspath(__file__))
OUTBASE = os.path.join(HERE, "data")
SHAPE_RAW = os.path.join(RME, "dat/data/SHAPE.test.data")
DMS_NORMED = os.path.join(RME, "processing-data/DMSseq/DMSseq.test.data.normed")

MOLS = {
    "ADDRSW":      ("SHAPE", "adenine_riboswitch",   "crystal 1Y26 (V. vulnificus add A-riboswitch)"),
    "CIDGMP":      ("SHAPE", "c-di-GMP_riboswitch",  "crystal 3IRW class-I c-di-GMP riboswitch"),
    "GLYCFN":      ("SHAPE", "glycine_riboswitch",   "glycine riboswitch (crystal/comparative)"),
    "HCV_domain2": ("SHAPE", "HCV_IRES_domain2",     "HCV IRES domain II (viral, NMR/comparative)"),
    "ASH1-E1":     ("DMS",   "ASH1_mRNA_element",    "yeast ASH1 mRNA localization element E1"),
    "ASH1-E2A":    ("DMS",   "ASH1_mRNA_element",    "yeast ASH1 mRNA localization element E2A"),
    "RPS28B":      ("DMS",   "RPS28B_mRNA_element",  "yeast RPS28B mRNA UTR element"),
}


def load_reactivity_table(path, react_col=2, clamp_neg=False):
    """RNA<TAB>Index<TAB>Reactivity<TAB>Base -> {rna: {pos1based: reactivity}}."""
    tab = {}
    with open(path) as f:
        next(f)  # header
        for ln in f:
            p = ln.rstrip("\n").split("\t")
            if len(p) <= react_col:
                continue
            try:
                v = float(p[react_col])
            except ValueError:
                continue
            if clamp_neg and v < 0:
                v = 0.0
            tab.setdefault(p[0], {})[int(p[1])] = v
    return tab


def read_fasta(path):
    return "".join(ln.strip() for ln in open(path) if not ln.startswith(">")).upper().replace("T", "U")


def read_ct(path):
    lines = open(path).read().splitlines()
    seq, pairs = [], set()
    for ln in lines[1:]:
        p = ln.split()
        if len(p) < 5:
            continue
        idx, base, partner = int(p[0]), p[1], int(p[4])
        seq.append(base)
        if partner > idx:
            pairs.add((idx - 1, partner - 1))
    return "".join(seq).upper().replace("T", "U"), pairs


def span_hist(pairs):
    h = {"<200": 0, "200-1000": 0, ">1000": 0}
    for i, j in pairs:
        d = j - i
        h["<200" if d < 200 else ("200-1000" if d <= 1000 else ">1000")] += 1
    return h


def main():
    shape_tab = load_reactivity_table(SHAPE_RAW, react_col=2, clamp_neg=False)
    dms_tab = load_reactivity_table(DMS_NORMED, react_col=2, clamp_neg=True)
    made, refused = [], []
    for name, (kind, family, ref) in MOLS.items():
        fa = os.path.join(RME, "dat/sequence", name + ".fa")
        ct = os.path.join(RME, "dat/structure", name + ".ct")
        seq = read_fasta(fa)
        seq_ct, pairs = read_ct(ct)
        L = len(seq)
        table = (shape_tab if kind == "SHAPE" else dms_tab).get(name, {})
        react = [table.get(i + 1, -999.0) for i in range(L)]
        n_data = sum(1 for r in react if r != -999)
        pairs = {(i, j) for (i, j) in pairs if j - i >= 4}

        # SENSE CHECK: paired should be LESS reactive than unpaired
        paired_idx = set(x for p in pairs for x in p)
        pv = [react[i] for i in range(L) if i in paired_idx and react[i] != -999]
        uv = [react[i] for i in range(L) if i not in paired_idx and react[i] != -999]
        mp = sum(pv) / len(pv) if pv else 0.0
        mu = sum(uv) / len(uv) if uv else 0.0
        sense_ok = mp < mu
        tag = "OK" if sense_ok else "INVERTED->REFUSED"
        print("[%-4s] %-12s L=%4d pairs=%3d cov=%2d%%  paired_react=%.3f unpaired_react=%.3f  sense=%s"
              % (kind, name, L, len(pairs), round(100 * n_data / L), mp, mu, tag))
        if not sense_ok:
            refused.append(name); continue

        out = os.path.join(OUTBASE, name)
        os.makedirs(out, exist_ok=True)
        with open(os.path.join(out, name + ".fasta"), "w") as w:
            w.write(">%s\n%s\n" % (name, seq))
        with open(os.path.join(out, name + ".shape"), "w") as w:
            for i, r in enumerate(react):
                w.write("%d\t%s\n" % (i + 1, r))
        with open(os.path.join(out, name + ".map"), "w") as w:
            for i, r in enumerate(react):
                w.write("%d\t%.6f\t0.000000\t%s\n" % (i + 1, r, seq[i]))
        json.dump({"id": name, "family": family, "reactivity_kind": kind, "length": L,
                   "sequence": seq, "pairs": sorted([list(p) for p in pairs]),
                   "n_gold_pairs": len(pairs), "span_hist": span_hist(pairs),
                   "n_shape_data": n_data, "reactivity_coverage": round(n_data / L, 3),
                   "paired_react_mean": round(mp, 3), "unpaired_react_mean": round(mu, 3),
                   "reference_note": ref, "leakage_free": True, "stderr_is_placeholder": True,
                   "reactivity_source": ("dat/data/SHAPE.test.data" if kind == "SHAPE"
                                         else "processing-data/DMSseq/DMSseq.test.data.normed (neg clamped 0)"),
                   "source": "lulab/RME example/"},
                  open(os.path.join(out, "gold.json"), "w"))
        made.append(name)
    print("\n[done] wrote %d: %s" % (len(made), made))
    if refused:
        print("[REFUSED - inverted sense]:", refused)


if __name__ == "__main__":
    main()
