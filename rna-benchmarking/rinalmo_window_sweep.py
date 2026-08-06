#!/usr/bin/env python
"""
rinalmo_window_sweep.py — RiNALMo long-range diagnostic sweep on the SAME 20%
stratified ArchiveII+RNAStralign sample (seed 1016) used by the 4-model benchmark.

THREE MODES (Step 2: context length / windowing / long-range folding):

  --mode window  (default)  plain windowing. Grid: window in {200,300,400,600,800} x
                 overlap in {50,75,90}% = 15 configs, each greedy-decoded at tau in
                 {0.1..0.5}. RoPE at the trained default. Reproduces the original sweep.

  --mode rope    same window x overlap grid, but with inference-time RoPE phase
                 rescaling applied to the backbone first (--rope {linear,ntk,yarn},
                 --rope-factor F). Tests whether rescaled phases let LARGER windows
                 (400/600/800) recover long-range pairs without the calibration
                 collapse we measured at the trained RoPE.

  --mode dual    the two-stage local+global coarse-to-fine decode (one config, swept
                 over tau): local win<=--local-win (trained RoPE, short-span) fused with
                 a global channel (--global-source rope, win=--global-win, RoPE
                 --rope/--rope-factor) that owns |i-j| > --long-sep.

TELEMETRY: every (config, tau) reports micro/macro F1 AND span-stratified micro F1 in
three pairing-span buckets -- <200, 200-1000, >1000 nt -- at overall and per-tier scope,
so we can see EXACTLY where the recall ceiling breaks and whether a change lifts it.

DECONTAMINATION FILTER: --clean-only restricts scoring to provably-unseen (near-clean)
members using rna-benchmarking/results_decontamination_flags.json (run decontamination.py
first). --tier xl restricts to one length tier. Together: the honest long-range test on
provably-unseen xl rRNAs.

Per-sequence dedup: configs that produce the SAME tiling for a sequence share one set of
forward passes. Sequences run longest-first (heavy xl rRNAs first). Scored vs real
ground-truth, exact base-pair match, min_sep>=4, IDENTICAL metrics to benchmark_real.
Out: results_window_sweep.summary.json (+ periodic partial dumps).
"""
from __future__ import annotations
import os, sys, json, time, argparse
import numpy as np
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import benchmark_real as B
from datasets import load_dataset

WINS = [200, 300, 400, 600, 800]
OVL  = [0.50, 0.75, 0.90]
TAUS = [0.1, 0.2, 0.3, 0.4, 0.5]

# pairing-span buckets for the long-range diagnostic.
SPANS = ("<200", "200-1000", ">1000")
def span_of(i, j):
    d = abs(i - j)
    return SPANS[0] if d < 200 else (SPANS[1] if d <= 1000 else SPANS[2])


def windowed_cm(uf, model, tok, seq, device, win, step):
    """Mean-present merged contact map for one (win, step) tiling (== benchmark_real)."""
    L = len(seq)
    if L <= win:
        return uf._rinalmo_ss_contactmap(model, tok, seq, device, reactivity=None)
    acc = np.zeros((L, L), dtype=np.float32)
    cnt = np.zeros((L, L), dtype=np.float32)
    starts = list(range(0, max(1, L - win + 1), step))
    if starts[-1] != L - win:
        starts.append(L - win)
    for s in starts:
        e = min(s + win, L)
        cm = uf._rinalmo_ss_contactmap(model, tok, seq[s:e], device, reactivity=None)
        w = cm.shape[0]
        acc[s:s+w, s:s+w] += cm
        cnt[s:s+w, s:s+w] += 1.0
    cnt[cnt == 0] = 1.0
    return acc / cnt


def tiling_key(L, win, step):
    return "single" if L <= win else (win, step)


def n_windows(L, win, step):
    if L <= win:
        return 1
    s = list(range(0, max(1, L - win + 1), step))
    if s[-1] != L - win:
        s.append(L - win)
    return len(s)


class Acc:
    """micro (tp/fp/fn) + macro (sum f1, n) + span-bucketed micro at overall/tier."""
    def __init__(self):
        self.micro = defaultdict(lambda: [0, 0, 0])               # scope -> [tp,fp,fn]
        self.macro = defaultdict(lambda: [0.0, 0])                # scope -> [sum_f1, n]
        self.span = defaultdict(lambda: {s: [0, 0, 0] for s in SPANS})  # scope -> bucket -> [tp,fp,fn]

    def add(self, tier, family, pred, gt, m):
        tp_pairs, fp_pairs, fn_pairs = pred & gt, pred - gt, gt - pred
        for scope in (("overall",), ("tier", tier), ("family", family)):
            mi = self.micro[scope]; mi[0] += m["tp"]; mi[1] += m["fp"]; mi[2] += m["fn"]
            ma = self.macro[scope]; ma[0] += m["f1"]; ma[1] += 1
            sp = self.span[scope]
            for (i, j) in tp_pairs: sp[span_of(i, j)][0] += 1
            for (i, j) in fp_pairs: sp[span_of(i, j)][1] += 1
            for (i, j) in fn_pairs: sp[span_of(i, j)][2] += 1

    @staticmethod
    def _f1(tp, fp, fn):
        p = tp / (tp + fp) if (tp + fp) else 0.0
        r = tp / (tp + fn) if (tp + fn) else 0.0
        return p, r, (2 * p * r / (p + r) if (p + r) else 0.0)

    def _span_dump(self, scope):
        out = {}
        for b, (tp, fp, fn) in self.span[scope].items():
            p, r, f = self._f1(tp, fp, fn)
            out[b] = {"n_gt": tp + fn, "micro_p": round(p, 4), "micro_r": round(r, 4), "micro_f1": round(f, 4)}
        return out

    def dump(self):
        out = {}
        for scope, (tp, fp, fn) in self.micro.items():
            p, r, f = self._f1(tp, fp, fn)
            sf, n = self.macro[scope]
            d = {"n": n, "micro_p": round(p, 4), "micro_r": round(r, 4),
                 "micro_f1": round(f, 4), "macro_f1": round(sf / n, 4) if n else 0.0,
                 "span": self._span_dump(scope)}
            if len(scope) == 1:
                out["overall"] = d
            else:
                out.setdefault(scope[0], {})[scope[1]] = d
        return out


def build_configs(mode):
    if mode == "dual":
        return [("dual", 0, 0)]
    return [(w, max(1, int(round(w * (1.0 - o)))), int(round(o * 100))) for w in WINS for o in OVL]


def load_clean_flags():
    p = os.path.join(HERE, "results_decontamination_flags.json")
    if not os.path.exists(p):
        sys.exit("[error] --clean-only/--tier filter needs results_decontamination_flags.json; "
                 "run `./.venv/bin/python decontamination.py` first.")
    return json.load(open(p))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["window", "rope", "dual"], default="window")
    ap.add_argument("--rope", choices=["none", "linear", "ntk", "yarn"], default="none",
                    help="RoPE rescaling for --mode rope/dual (global channel).")
    ap.add_argument("--rope-factor", type=float, default=2.0)
    ap.add_argument("--local-win", type=int, default=200, help="--mode dual: stage-1 local window")
    ap.add_argument("--local-ovl", type=float, default=0.75)
    ap.add_argument("--global-source", choices=["rope", "none"], default="rope", help="--mode dual stage-2")
    ap.add_argument("--global-win", type=int, default=1000)
    ap.add_argument("--global-ovl", type=float, default=0.50)
    ap.add_argument("--long-sep", type=int, default=200, help="span boundary local|global")
    ap.add_argument("--crop", type=int, default=0, help="center-crop nt per interior edge")
    ap.add_argument("--clean-only", action="store_true", help="provably-unseen (near-clean) members only")
    ap.add_argument("--tier", default="", help="restrict to one tier (short/medium/long/xl)")
    ap.add_argument("--frac", type=float, default=0.20)
    ap.add_argument("--seed", type=int, default=1016)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--wins", default="", help="comma list overriding the window grid (e.g. 200,400,800)")
    ap.add_argument("--ovls", default="", help="comma list of overlap fractions (e.g. 0.75)")
    ap.add_argument("--taus", default="", help="comma list of taus (e.g. 0.1)")
    ap.add_argument("--out", default=os.path.join(HERE, "results_window_sweep"))
    args = ap.parse_args()

    global WINS, OVL, TAUS
    if args.wins:
        WINS = [int(x) for x in args.wins.split(",")]
    if args.ovls:
        OVL = [float(x) for x in args.ovls.split(",")]
    if args.taus:
        TAUS = [float(x) for x in args.taus.split(",")]

    CONFIGS = build_configs(args.mode)

    rows = []
    for dn in ["multimolecule/archiveii", "multimolecule/rnastralign"]:
        ds = load_dataset(dn); sp = "test" if "test" in ds else list(ds.keys())[0]
        short = dn.split("/")[-1]
        for ex in ds[sp]:
            rows.append({"dataset": short, "id": ex["id"], "family": ex.get("family", "NA"),
                         "sequence": ex["sequence"], "ss": ex["secondary_structure"]})
    sample = B.stratified_sample(rows, args.frac, args.seed,
                                 strat_key=lambda r: (r["dataset"], r["family"]))
    for r in sample:
        r["tier"] = B.tier_of(len(r["sequence"]))

    # decontamination + tier filters
    if args.clean_only or args.tier:
        flags = load_clean_flags() if args.clean_only else None
        kept = []
        for r in sample:
            if args.tier and r["tier"] != args.tier:
                continue
            if args.clean_only:
                fl = flags.get(r["id"])
                if fl is None or fl["near"]:   # drop contaminated (or unscreened) seqs
                    continue
            kept.append(r)
        print(f"[filter] clean_only={args.clean_only} tier={args.tier or 'all'}: "
              f"{len(sample)} -> {len(kept)} seqs", flush=True)
        sample = kept

    sample.sort(key=lambda r: -len(r["sequence"]))   # longest-first
    if args.limit:
        sample = sample[:args.limit]
    n = len(sample)

    uf = B.load_engine(os.path.abspath(os.path.join(HERE, "..", "src", "ultrafold", "Ultrafold.py")))
    tok, model = uf._load_rinalmo_ss(args.device)

    # RoPE regime for the whole run: 'rope' mode applies it globally to every window;
    # 'window' mode forces the trained default; 'dual' manages RoPE internally.
    if args.mode == "rope" and args.rope != "none":
        k = uf.configure_rinalmo_rope(model, args.rope, args.rope_factor)
        print(f"[rope] mode=rope applied {args.rope} factor {args.rope_factor} to {k} modules", flush=True)
    else:
        uf.reset_rinalmo_rope(model)

    def cm_for(seq, key):
        """Contact map for one tiling key (window mode) or the dual-stage map (dual)."""
        if args.mode == "dual":
            return uf._rinalmo_dual_stage_map(
                model, tok, seq, args.device, local_win=args.local_win, local_ovl=args.local_ovl,
                global_source=args.global_source, global_win=args.global_win, global_ovl=args.global_ovl,
                long_sep=args.long_sep, crop=args.crop,
                rope_method=(None if args.rope == "none" else args.rope), rope_factor=args.rope_factor)
        if key == "single":
            return uf._rinalmo_ss_contactmap(model, tok, seq, args.device, reactivity=None)
        w, s = key
        return windowed_cm(uf, model, tok, seq, args.device, w, s)

    acc = {(c[0], c[2]): {t: Acc() for t in TAUS} for c in CONFIGS}
    t0 = time.time(); done = 0

    def cfg_label(c):
        return "dual" if args.mode == "dual" else f"win{c[0]}_ovl{c[2]}"

    def write_partial(tag):
        meta = {"mode": args.mode, "rope": args.rope, "rope_factor": args.rope_factor,
                "clean_only": args.clean_only, "tier": args.tier or "all", "taus": TAUS,
                "frac": args.frac, "seed": args.seed, "spans": list(SPANS)}
        if args.mode == "dual":
            meta.update({"local_win": args.local_win, "global_source": args.global_source,
                         "global_win": args.global_win, "long_sep": args.long_sep, "crop": args.crop})
        summary = {"config": meta, "n_seqs": n, "progress": tag,
                   "elapsed_min": round((time.time() - t0) / 60, 1),
                   "results": {cfg_label(c): {f"tau{t}": acc[(c[0], c[2])][t].dump() for t in TAUS}
                               for c in CONFIGS}}
        json.dump(summary, open(args.out + ".summary.json", "w"), indent=2)

    for idx, r in enumerate(sample):
        seq = r["sequence"].replace("T", "U").replace("t", "u").upper()
        L = len(seq); tier = r["tier"]; fam = r["family"]
        gt = {(i, j) for (i, j) in B.db_to_pairs(r["ss"]) if j - i >= B.MIN_SEP}
        if not gt:
            continue
        # group configs by tiling key so each distinct tiling is computed once
        keymap = defaultdict(list)
        for c in CONFIGS:
            keymap[("dual" if args.mode == "dual" else tiling_key(L, c[0], c[1]))].append(c)
        for key, cfgs in keymap.items():
            cm = cm_for(seq, key)
            done += 1
            for c in cfgs:
                for t in TAUS:
                    pred = B.pairs_greedy(cm, t)
                    m = B.metrics(pred, gt, L)
                    acc[(c[0], c[2])][t].add(tier, fam, pred, gt, m)
            del cm
        if idx % 50 == 0 or idx == n - 1:
            el = time.time() - t0
            eta = (el / (idx + 1) * (n - idx - 1)) / 60
            print(f"[{idx+1}/{n}] L={L} el={el/60:.1f}m eta={eta:.1f}m", flush=True)
            write_partial(f"{idx+1}/{n}")

    write_partial("done")

    # console summary: span-stratified micro-F1 of the best tau per config
    print(f"\n=== sweep done: mode={args.mode} rope={args.rope}({args.rope_factor}) "
          f"{n} seqs tier={args.tier or 'all'} clean_only={args.clean_only}, "
          f"{round((time.time()-t0)/60,1)} min ===")
    print(f"{'config':18s} {'tau':>4s} {'mic<200':>8s} {'mic200-1k':>10s} {'mic>1k':>8s} {'overall':>8s}")
    for c in CONFIGS:
        best = max(TAUS, key=lambda t: acc[(c[0], c[2])][t].dump()["overall"]["micro_f1"])
        d = acc[(c[0], c[2])][best].dump()["overall"]
        sp = d["span"]
        print(f"{cfg_label(c):18s} {best:4.1f} {sp['<200']['micro_f1']:8.4f} "
              f"{sp['200-1000']['micro_f1']:10.4f} {sp['>1000']['micro_f1']:8.4f} {d['micro_f1']:8.4f}")


if __name__ == "__main__":
    main()
