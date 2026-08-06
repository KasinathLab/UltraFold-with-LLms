#!/usr/bin/env python
"""
compare_backbones.py — backbone-agnostic head-to-head SS comparison harness.

Goal: compare alternative RNA foundation-model backbones (RiNALMo today; EVA / a
long-context substitute next) for secondary-structure prediction, on our exact
benchmark (20% length-stratified ArchiveII+RNAStralign, seed 1016), with uniform
metrics and the decontamination screen.

=== DESIGN DECISION (important) ===
EVA and LoRNASH-class models are GENERATIVE sequence models with NO trained
secondary-structure head. A contact map therefore cannot be read off their
embeddings for free -- a randomly initialized projection is noise (~0 F1). The only
valid comparison gives EVERY backbone the SAME small, TRAINED probe head:

    frozen backbone -> per-token hidden states (L x D)
      -> outer-concat pair rep (L x L x 2D)
      -> trainable ProbeHead (linear projection + shallow 2D ResNet -> 1)
      -> symmetric L x L logits -> sigmoid.

The probe is trained on a DECONTAMINATED train split and evaluated on the held-out
test set; doing this for RiNALMo's *frozen base* too makes the comparison
head-controlled (it isolates embedding quality, not head capacity). This file is the
EVALUATION engine + provider abstraction. Probe TRAINING and the EVA/substitute
embedders are the next step (see `Embedder` registry stubs).

A `ContactMapProvider` returns a symmetric L x L probability map in [0,1] for a
sequence; the harness decodes it (greedy valid-structure @ tau) and scores it. Two
providers are wired now:
  * RiNALMoProvider  -- the shipped/tuned trained SS head (our reference).
  * ProbeProvider    -- frozen embedder + trained ProbeHead (EVA/RiNALMo-base/...);
                        usable once an embedder is registered and a head is trained.

Metrics (reusing benchmark_real, so identical to the 4-model benchmark): exact-pair
match, min_sep>=4, candidate space = sep>=4 only; micro-F1, macro-F1, MCC per length
tier (short<=150, medium 151-600, long 601-1200, xl>1200) and overall. Plus
span-stratified RECALL (<200 / 200-1000 / >1000 nt) to isolate long-range recovery.

Decontamination: a k=15, 2-bit, containment>=0.8 screen vs bpRNA-1m (reused from
results_decontamination_flags.json, or computed inline with --screen-inline). Two
report blocks: FULL pooled set, and PROVABLY-UNSEEN per family (5S, tRNA, group I).
"""
from __future__ import annotations
import os, sys, json, time, argparse
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
import numpy as np
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import benchmark_real as B
from datasets import load_dataset

SPANS = ("<200", "200-1000", ">1000")
CLEAN_FAMILIES = ["5S_rRNA", "tRNA", "group_I_intron"]   # the only families with enough clean members
FLAGS_PATH = os.path.join(HERE, "results_decontamination_flags.json")


def span_of(i, j):
    d = abs(i - j)
    return SPANS[0] if d < 200 else (SPANS[1] if d <= 1000 else SPANS[2])


# ===================== contamination screen (k=15 containment) =================
def _kmers(s, K=15):
    M2 = {"A": 0, "C": 1, "G": 2, "U": 3}
    out = []; v = 0; valid = 0
    for ch in s:
        b = M2.get(ch, -1)
        if b < 0:
            valid = 0; v = 0; continue
        v = ((v << 2) | b) & ((1 << (2 * K)) - 1); valid += 1
        if valid >= K:
            out.append(v)
    return out


def _norm(s):
    return s.replace("T", "U").replace("t", "u").upper().replace("-", "").replace(" ", "")


def load_or_build_clean_flags(sample, inline=False):
    """Return {id: near_bool}. Prefer the cached flags file; otherwise (or with
    --screen-inline) run the k=15 / 0.8-containment screen vs bpRNA-1m here."""
    if os.path.exists(FLAGS_PATH) and not inline:
        flags = json.load(open(FLAGS_PATH))
        return {i: bool(v["near"]) for i, v in flags.items()}
    print("[decontam] running inline k=15 containment screen vs bpRNA-1m ...", flush=True)
    bp = load_dataset("multimolecule/bprna")["train"]
    exact = set(); kuniv = set()
    for ex in bp:
        s = _norm(ex["sequence"]); exact.add(s)
        for km in _kmers(s):
            kuniv.add(km)
    near = {}
    for r in sample:
        s = _norm(r["sequence"]); ks = _kmers(s)
        cont = (sum(1 for km in ks if km in kuniv) / len(ks)) if ks else 0.0
        near[r["id"]] = (s in exact) or cont >= 0.8
    return near


# ===================== probe head (trainable, shared across backbones) =========
def build_probe_head(in_dim, hidden=128, n_blocks=4, kernel=3, norm="instance"):
    """outer-concat(L x L x 2*in_dim) -> proj -> shallow 2D ResNet -> 1, symmetrized.
    Mirrors RiNALMo's SS-head shape so the comparison is head-architecture-controlled.
    Returned untrained; train on a decontaminated split before use.

    norm: "instance" -> nn.InstanceNorm2d (the published band-mode head; normalizes each channel
          over the WHOLE map's H*W, so a block-tiled forward is NOT composable -- tiles couple
          through global spatial stats, the -4.6pt near-recall cost seen in Part A).
          "channel" -> ChannelNorm, per-CELL LayerNorm over channels only. Each cell's norm depends
          only on its own channel vector, so a tiled forward equals the full forward EXACTLY (only
          the local conv RF crosses cells, covered by the halo). This is the Part-B norm that makes
          the tiled head composable by construction."""
    import torch
    from torch import nn

    class ChannelNorm(nn.Module):
        """LayerNorm over channels at each (h,w) cell (affine=False, matching InstanceNorm's
        param-free convention). Per-cell -> block-tile composable."""
        def __init__(self, c, eps=1e-5):
            super().__init__(); self.eps = eps

        def forward(self, x):                            # (B,C,H,W)
            mu = x.mean(1, keepdim=True)
            var = x.var(1, keepdim=True, unbiased=False)
            return (x - mu) / torch.sqrt(var + self.eps)

    def make_norm(c):
        return ChannelNorm(c) if norm == "channel" else nn.InstanceNorm2d(c)

    class ConvBlock(nn.Module):
        def __init__(self, c, k):
            super().__init__()
            self.c1 = nn.Conv2d(c, c, 1); self.n1 = make_norm(c)
            self.c2 = nn.Conv2d(c, c, k, padding="same"); self.n2 = make_norm(c)
            self.act = nn.ReLU()

        def forward(self, x):
            r = x
            x = self.act(self.n1(self.c1(x)))
            x = self.act(self.n2(self.c2(x)))
            return x + r

    class ProbeHead(nn.Module):
        def __init__(self):
            super().__init__()
            self.proj = nn.Linear(2 * in_dim, hidden)
            self.blocks = nn.ModuleList([ConvBlock(hidden, kernel) for _ in range(n_blocks)])
            self.out = nn.Conv2d(hidden, 1, kernel, padding="same")

        def forward(self, emb):                      # emb: (B, L, D)
            b, L, D = emb.shape
            left = emb.unsqueeze(2).expand(b, L, L, D)
            right = emb.unsqueeze(1).expand(b, L, L, D)
            x = self.proj(torch.cat([left, right], -1)).permute(0, 3, 1, 2)
            for blk in self.blocks:
                x = blk(x)
            x = self.out(x)
            x = x.triu(1)
            x = x + x.transpose(-1, -2)
            return x.squeeze(1)                       # (B, L, L) logits

    return ProbeHead()


def tile_logits(head, emb_rows, emb_cols):
    """RAW (un-symmetrized) pair logits for two token ranges, reusing the trained head's
    proj/blocks/out EXACTLY. emb_rows (Tr,D), emb_cols (Tc,D) -> (Tr,Tc).

    Bypasses head.forward's internal triu(1)+transpose so symmetrization is done ONCE at the
    full-map level (see ProbeProvider._map_tiled): averaging per-tile would halve off-diagonal
    long-range cells. Row index = first token range (i), col index = second (j), matching
    head.forward's outer-concat order [emb[i], emb[j]]."""
    import torch
    Tr, D = emb_rows.shape
    Tc = emb_cols.shape[0]
    left = emb_rows[:, None, :].expand(Tr, Tc, D)
    right = emb_cols[None, :, :].expand(Tr, Tc, D)
    x = head.proj(torch.cat([left, right], -1)).permute(2, 0, 1).unsqueeze(0)  # (1,hidden,Tr,Tc)
    for blk in head.blocks:
        x = blk(x)
    x = head.out(x)                                  # (1,1,Tr,Tc)
    return x[0, 0]                                    # (Tr,Tc) RAW logits


# ===================== embedder registry (frozen backbones) ====================
def embed_rinalmo_base(uf, device):
    """Frozen-RiNALMo-base per-token embeddings (the head-controlled fairness control,
    and the template every other backbone embedder follows: seq -> (L, D) hidden states
    with special tokens stripped)."""
    import torch
    tok, model = uf._load_rinalmo_ss(device)

    def embed(seq):
        enc = tok(seq, return_tensors="pt")
        enc = {k: v.to(device) for k, v in enc.items()}
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16) if str(device).startswith("cuda") \
                else _nullctx():
            out = model.model(input_ids=enc["input_ids"], attention_mask=enc.get("attention_mask"))
        h = out.last_hidden_state[0].float()         # (T, 1280) incl special tokens
        decoded = tok.decode(enc["input_ids"][0], skip_special_tokens=True).replace(" ", "")
        # RnaTokenizer adds one CLS at front + EOS at end; strip to the real residues.
        return h[1:1 + len(decoded)]                 # (L, 1280)

    return embed, 1280


def _nullctx():
    import contextlib
    return contextlib.nullcontext()


def _eva_factory(size):
    # EVA (GENTEL-Lab/EVA): long-context (8192) MoE RNA LM, loaded kernel-free via
    # eva_backbone (plain-PyTorch grouped MoE). Causal/decoder-only; whole sequence in
    # one pass (no windowing). embed_fn ignores `uf`.
    def f(uf, device):
        import eva_backbone
        return eva_backbone.make_eva_embedder(size, device)
    return f


def _dgrna_factory():
    # DGRNA (github.com/TimothyChen225/DGRNA): ~100M bidirectional attention-Mamba2 RNA
    # encoder, loaded via dgrna_backbone (mamba-ssm + flash-attn kernels, version-skew
    # shimmed). BIDIRECTIONAL (reads RNA both ways) -> the strongest domain fit vs EVA's
    # causal decoder; whole sequence one pass. embed_fn ignores `uf`.
    def f(uf, device):
        import dgrna_backbone
        return dgrna_backbone.make_dgrna_embedder(device)
    return f


EMBEDDERS = {
    # name -> factory(uf, device) -> (embed_fn, hidden_dim)
    "rinalmo-base": embed_rinalmo_base,
    "eva-1.4b": _eva_factory("EVA_1.4B_CLM"),
    "eva-437m": _eva_factory("EVA_437M"),
    "eva-145m": _eva_factory("EVA_145M"),
    "dgrna": _dgrna_factory(),
    # LoRNASH stays unwired: it's a pre-mRNA/splicing model (OOD for mature-ncRNA SS)
    # and is not released on HF.
}


# ===================== providers ==============================================
class RiNALMoProvider:
    """The shipped/tuned RiNALMo trained SS head -- our reference contact-map source."""
    WIN_BY_TIER = {"short": None, "medium": 400, "long": 200, "xl": 200}
    OVL = 0.75

    def __init__(self, uf, device, mode="tuned"):
        self.uf = uf; self.device = device; self.mode = mode
        self.tok, self.model = uf._load_rinalmo_ss(device)
        self.name = f"rinalmo-{mode}"

    def contactmap(self, seq, length, tier):
        uf = self.uf
        if self.mode == "dual":
            return uf._rinalmo_dual_stage_map(self.model, self.tok, seq, self.device)
        if self.mode == "shipped":
            win, ovl = 150, 30 / 150.0
        else:  # tuned adaptive per-tier window
            win = self.WIN_BY_TIER.get(tier); ovl = self.OVL
        if win is None or length <= win:
            return uf._rinalmo_ss_contactmap(self.model, self.tok, seq, self.device, reactivity=None)
        step = max(1, int(round(win * (1.0 - ovl))))
        return uf._rinalmo_windowed_map(self.model, self.tok, seq, self.device, win, step)


class ProbeProvider:
    """Frozen backbone embedder + trained ProbeHead. Works once an embedder is
    registered (EMBEDDERS) and a head checkpoint is supplied (--probe-ckpt)."""
    def __init__(self, embedder_name, uf, device, head_ckpt=None, hidden=128, n_blocks=4,
                 tiled=False, tile=320, halo=8, norm="instance"):
        import torch
        if embedder_name not in EMBEDDERS:
            raise NotImplementedError(
                f"embedder {embedder_name!r} not registered. Available: {list(EMBEDDERS)}. "
                "EVA / long-context substitutes are the next step (register an embed(seq)->(L,D) fn).")
        self.embed, self.dim = EMBEDDERS[embedder_name](uf, device)
        self.device = device; self.name = f"probe-{embedder_name}"
        # anti-silent-misload (Stage-0): instance & channel heads have BYTE-IDENTICAL state_dict keys,
        # so loading a channel-norm checkpoint as norm="instance" (the default) succeeds silently and
        # corrupts every prediction -- indistinguishable from OOD collapse. If the checkpoint ships a
        # sidecar <ckpt>.json with a "norm" field, that field is authoritative.
        if head_ckpt and os.path.exists(str(head_ckpt) + ".json"):
            _m = json.load(open(str(head_ckpt) + ".json"))
            _cknorm = _m.get("norm")
            if _cknorm and _cknorm != norm:
                print(f"[ProbeProvider] norm resolved from checkpoint meta: {_cknorm!r} "
                      f"(caller passed {norm!r}) for {os.path.basename(str(head_ckpt))}", flush=True)
                norm = _cknorm
        self.head = build_probe_head(self.dim, hidden=hidden, n_blocks=n_blocks, norm=norm).to(device).eval()
        # block-tiled long-range mode (off by default -> band-mode results reproduce byte-for-byte)
        self.tiled = tiled; self.tile = tile; self.halo = halo
        self.amp = True   # gates flip this off for a clean fp32 tiled==full equality check
        if head_ckpt:
            self.head.load_state_dict(torch.load(head_ckpt, map_location=device))
            self.trained = True
        else:
            self.trained = False   # UNTRAINED -> output is noise; eval will warn.

    WIN_BY_TIER = {"short": None, "medium": 400, "long": 200, "xl": 200}   # match RiNALMo tuned
    OVL = 0.75
    TILED_MINLEN = 700   # <= this fits a full forward; only tile longer seqs

    def _ac(self):
        import torch
        return torch.amp.autocast("cuda", dtype=torch.bfloat16) \
            if (str(self.device).startswith("cuda") and self.amp) else _nullctx()

    def _map(self, subseq, emb=None):
        import torch
        if emb is None:
            emb = self.embed(subseq)
        emb = emb.to(self.device).unsqueeze(0)
        with torch.no_grad(), self._ac():
            logits = self.head(emb)[0]
        cm = torch.sigmoid(logits).float().cpu().numpy()
        return (cm + cm.T) / 2.0

    def _map_tiled(self, seq, emb=None):
        """Block-tiled full L x L map for long sequences: embed the WHOLE sequence once, then
        compute every UPPER-TRIANGLE block of the head's output with a conv halo, so off-diagonal
        (|i-j| > band) pairs are produced instead of dropped. Peak GPU ~ O(tile^2), independent of L.

        Symmetrize ONCE, in logit space, with the head's own triu(1)+transpose convention -- NOT
        (cm+cm.T)/2, which would halve every off-diagonal long-range cell. Crop each tile back using
        the CLIPPED halo origin (never a fixed [halo:halo+tile] slice) so edge blocks stay aligned."""
        import torch
        L = len(seq)
        if L <= self.TILED_MINLEN:
            return self._map(seq, emb=emb)
        tile, halo = self.tile, self.halo
        if emb is None:
            emb = self.embed(seq)                              # (L, D), one bidirectional pass
        emb = emb.to(self.device)
        cm_logits = np.zeros((L, L), np.float32)
        with torch.no_grad(), self._ac():
            for ra in range(0, L, tile):
                ra_e = min(ra + tile, L)
                for cb in range(ra, L, tile):                  # upper-triangle blocks only
                    cb_e = min(cb + tile, L)
                    r0, r1 = max(0, ra - halo), min(L, ra_e + halo)
                    c0, c1 = max(0, cb - halo), min(L, cb_e + halo)
                    tl = tile_logits(self.head, emb[r0:r1], emb[c0:c1]).float()
                    inner = tl[ra - r0:ra_e - r0, cb - c0:cb_e - c0]
                    cm_logits[ra:ra_e, cb:cb_e] = inner.cpu().numpy()
        cm_logits = np.triu(cm_logits, 1)
        cm_logits = cm_logits + cm_logits.T                    # mirror (head convention), not average
        return 1.0 / (1.0 + np.exp(-np.clip(cm_logits, -60.0, 60.0)))  # overflow-safe sigmoid

    def contactmap(self, seq, length, tier):
        # tiled long-range mode: only kicks in past TILED_MINLEN, so short/medium stay identical to
        # band mode (comparability preserved); long/xl get the full off-diagonal map.
        if self.tiled and length > self.TILED_MINLEN:
            return self._map_tiled(seq)
        # window long/xl exactly like RiNALMo's tuned policy so neither the 1024-token
        # context nor the L x L head OOMs, and the comparison stays apples-to-apples.
        win = self.WIN_BY_TIER.get(tier)
        if win is None or length <= win:
            return self._map(seq)
        step = max(1, int(round(win * (1.0 - self.OVL))))
        starts = list(range(0, max(1, length - win + 1), step))
        if starts[-1] != length - win:
            starts.append(length - win)
        acc = np.zeros((length, length), np.float32); cnt = np.zeros((length, length), np.float32)
        for s in starts:
            e = min(s + win, length)
            cm = self._map(seq[s:e]); w = cm.shape[0]
            acc[s:s+w, s:s+w] += cm; cnt[s:s+w, s:s+w] += 1.0
        cnt[cnt == 0] = 1.0
        return acc / cnt


def make_provider(spec, uf, device, head_ckpt=None, tiled=False, tile=320, halo=8, norm="instance"):
    if spec.startswith("rinalmo"):
        mode = spec.split(":", 1)[1] if ":" in spec else "tuned"
        return RiNALMoProvider(uf, device, mode=mode)
    if spec.startswith("probe:"):
        # probe:<embedder>[@<ckpt>] -- per-spec ckpt overrides the global --probe-ckpt
        # so several backbones (each with its own trained head) compare in one run.
        body = spec.split(":", 1)[1]
        emb, _, ck = body.partition("@")
        return ProbeProvider(emb, uf, device, head_ckpt=(ck or head_ckpt),
                             tiled=tiled, tile=tile, halo=halo, norm=norm)
    raise ValueError(f"unknown provider spec {spec!r} (use rinalmo[:tuned|dual|shipped] or probe:<embedder>)")


# ===================== span-recall accumulator ================================
class SpanRecall:
    """recovered_gt / total_gt per span bucket, at overall + tier scope."""
    def __init__(self):
        self.rec = defaultdict(lambda: {s: [0, 0] for s in SPANS})   # scope -> bucket -> [recovered, total]

    def add(self, tier, pred, gt):
        for scope in ("overall", tier):
            d = self.rec[scope]
            for (i, j) in gt:
                b = span_of(i, j); d[b][1] += 1
                if (i, j) in pred:
                    d[b][0] += 1

    def dump(self):
        out = {}
        for scope, d in self.rec.items():
            out[scope] = {b: {"recall": round(r / t, 4) if t else None, "n_gt": t}
                          for b, (r, t) in d.items()}
        return out


# ===================== eval ====================================================
def evaluate(provider, sample, device, tau, partial_path=None):
    perseq = []; span = SpanRecall()
    t0 = time.time(); n = len(sample)
    untrained = getattr(provider, "trained", True) is False
    if untrained:
        print(f"[warn] provider {provider.name} has an UNTRAINED head -> scores are a noise floor.", flush=True)
    for idx, r in enumerate(sample):
        seq = r["sequence"].replace("T", "U").replace("t", "u").upper()
        L = len(seq)
        gt = {(i, j) for (i, j) in B.db_to_pairs(r["ss"]) if j - i >= B.MIN_SEP}
        if not gt:
            continue
        cm = provider.contactmap(seq, L, r["tier"])
        pred = B.pairs_greedy(cm, tau)
        m = B.metrics(pred, gt, L)
        perseq.append({"dataset": r["dataset"], "id": r["id"], "family": r["family"],
                       "tier": r["tier"], "L": L, "near": r["near"], "greedy": m})
        span.add(r["tier"], pred, gt)
        del cm
        if idx % 200 == 0 or idx == n - 1:
            el = time.time() - t0
            print(f"  [{provider.name}] {idx+1}/{n} el={el/60:.1f}m "
                  f"eta={el/(idx+1)*(n-idx-1)/60:.1f}m", flush=True)
        # periodic partial dump so an interruption leaves recoverable progress
        if partial_path and perseq and (idx % 1000 == 0 or idx == n - 1):
            try:
                json.dump({"provider": provider.name, "n_done": idx + 1, "n_scored": len(perseq),
                           "full": B.aggregate(perseq, "greedy"), "clean_per_family": family_clean_table(perseq),
                           "span_recall": span.dump()}, open(partial_path, "w"))
            except Exception:
                pass
    return perseq, span.dump()


def family_clean_table(perseq):
    """micro-F1 / MCC on PROVABLY-UNSEEN (near-clean) members of the focus families."""
    out = {}
    for fam in CLEAN_FAMILIES:
        clean = [r for r in perseq if r["family"] == fam and not r["near"]]
        if len(clean) < 5:
            out[fam] = {"n_clean": len(clean), "assessed": False}
            continue
        agg = B.aggregate(clean, "greedy")["overall"]
        out[fam] = {"n_clean": len(clean), "assessed": True,
                    "micro_f1": round(agg["micro_f1"], 4), "macro_f1": round(agg["macro_f1"], 4),
                    "micro_mcc": round(agg["micro_mcc"], 4)}
    return out


def print_tier_table(title, agg):
    print(f"\n--- {title} (micro-F1 / macro-F1 / micro-MCC) ---")
    print(f"{'tier':8s} {'n':>5s} {'microF1':>8s} {'macroF1':>8s} {'microMCC':>9s}")
    for tier in ["short", "medium", "long", "xl"]:
        d = agg.get("tier", {}).get(tier)
        if d:
            print(f"{tier:8s} {d['n']:5d} {d['micro_f1']:8.4f} {d['macro_f1']:8.4f} {d['micro_mcc']:9.4f}")
    o = agg["overall"]
    print(f"{'OVERALL':8s} {o['n']:5d} {o['micro_f1']:8.4f} {o['macro_f1']:8.4f} {o['micro_mcc']:9.4f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--providers", nargs="+", default=["rinalmo:tuned"],
                    help="rinalmo[:tuned|dual|shipped] and/or probe:<embedder>")
    ap.add_argument("--probe-ckpt", default=None, help="trained ProbeHead state_dict (for probe:* providers)")
    ap.add_argument("--tau", type=float, default=0.1)
    ap.add_argument("--frac", type=float, default=0.20)
    ap.add_argument("--seed", type=int, default=1016)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--tier", default="", help="restrict to one tier (debug/speed)")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--screen-inline", action="store_true", help="run the bpRNA-1m screen here vs reusing the flags file")
    ap.add_argument("--tiled", action="store_true",
                    help="block-tiled long-range mode for probe:* on long/xl (unlocks |i-j|>200 pairs)")
    ap.add_argument("--tile", type=int, default=320, help="tiled-mode block size (match train --max-len)")
    ap.add_argument("--halo", type=int, default=8, help="tiled-mode conv halo (>= receptive-field radius 5)")
    ap.add_argument("--norm", default="instance", choices=["instance", "channel"],
                    help="probe-head norm: 'channel' (per-cell, tile-composable) matches a Part-B tiled-trained head")
    ap.add_argument("--out", default=os.path.join(HERE, "results_compare_backbones"))
    args = ap.parse_args()

    # build the exact seed-1016 sample
    rows = []
    for dn in ["multimolecule/archiveii", "multimolecule/rnastralign"]:
        ds = load_dataset(dn); sp = "test" if "test" in ds else list(ds.keys())[0]
        short = dn.split("/")[-1]
        for ex in ds[sp]:
            rows.append({"dataset": short, "id": ex["id"], "family": ex.get("family", "NA"),
                         "sequence": ex["sequence"], "ss": ex["secondary_structure"]})
    sample = B.stratified_sample(rows, args.frac, args.seed, strat_key=lambda r: (r["dataset"], r["family"]))
    for r in sample:
        r["tier"] = B.tier_of(len(r["sequence"]))

    near = load_or_build_clean_flags(sample, inline=args.screen_inline)
    for r in sample:
        r["near"] = near.get(r["id"], True)   # unscreened -> treat as contaminated (conservative)

    if args.tier:
        sample = [r for r in sample if r["tier"] == args.tier]
    sample.sort(key=lambda r: -len(r["sequence"]))
    if args.limit:
        sample = sample[:args.limit]
    n_clean = sum(1 for r in sample if not r["near"])
    print(f"[sample] {len(sample)} seqs ({n_clean} provably-unseen) | tau={args.tau} | providers={args.providers}",
          flush=True)

    uf = B.load_engine(os.path.abspath(os.path.join(HERE, "..", "src", "ultrafold", "Ultrafold.py")))

    report = {"config": {"frac": args.frac, "seed": args.seed, "tau": args.tau,
                         "n_seqs": len(sample), "n_clean": n_clean, "tier": args.tier or "all",
                         "providers": args.providers, "spans": list(SPANS)}, "models": {}}

    for spec in args.providers:
        prov = make_provider(spec, uf, args.device, head_ckpt=args.probe_ckpt,
                             tiled=args.tiled, tile=args.tile, halo=args.halo, norm=args.norm)
        if getattr(prov, "tiled", False):
            print(f"[tiled] {prov.name}: block-tiled long-range mode ON "
                  f"(tile={args.tile} halo={args.halo}, >{ProbeProvider.TILED_MINLEN}nt)", flush=True)
        print(f"\n========== provider: {prov.name} ({spec}) ==========", flush=True)
        perseq, spans = evaluate(prov, sample, args.device, args.tau,
                                 partial_path=f"{args.out}.{prov.name}.partial.json")
        full = B.aggregate(perseq, "greedy")
        clean_fam = family_clean_table(perseq)
        report["models"][prov.name] = {"full": full, "clean_per_family": clean_fam,
                                       "span_recall": spans, "n_scored": len(perseq)}
        # console
        print_tier_table(f"{prov.name} FULL pooled", full)
        print(f"\n--- {prov.name} long-range RECALL by span (overall) ---")
        ov = spans.get("overall", {})
        for b in SPANS:
            e = ov.get(b, {})
            print(f"  span {b:9s} recall={str(e.get('recall')):>7s}  n_gt={e.get('n_gt', 0)}")
        print(f"\n--- {prov.name} PROVABLY-UNSEEN per family (decontaminated) ---")
        for fam, d in clean_fam.items():
            if d["assessed"]:
                print(f"  {fam:15s} n={d['n_clean']:4d} microF1={d['micro_f1']:.4f} MCC={d['micro_mcc']:.4f}")
            else:
                print(f"  {fam:15s} n={d['n_clean']:4d}  -- too few clean to assess --")
        json.dump(report, open(args.out + ".json", "w"), indent=2)

    print(f"\n[saved] {args.out}.json")


if __name__ == "__main__":
    main()
