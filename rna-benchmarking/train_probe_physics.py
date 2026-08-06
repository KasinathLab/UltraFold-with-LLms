#!/usr/bin/env python3
"""train_probe_physics.py — Stage C: Physics-as-Input Channel Probe Head.

Feeds both frozen DGRNA embeddings and ViennaRNA Base-Pair Probability (BPP) matrices
into the pair featurizer:
  x = Linear(2*in_dim + 1, hidden)(cat([left, right, bpp], dim=-1))

Allows the neural network head to learn the optimal weighting between thermodynamic
priors and RNA language model embeddings end-to-end.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import os
import random
import sys
import time
from collections import defaultdict
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import benchmark_real as B
import compare_backbones as C
import physics_features as pf
from datasets import load_dataset


HERE = os.path.dirname(os.path.abspath(__file__))


def seed_everything(seed, torch):

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def sha8(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()[
        :8
    ]


def build_physics_probe_head(
    in_dim: int, hidden: int = 128, n_blocks: int = 4, kernel: int = 5
):
    import torch
    from torch import nn

    class ConvBlock(nn.Module):

        def __init__(self, channels, k):
            super().__init__()
            p = k // 2
            self.c1 = nn.Conv2d(channels, channels, k, padding=p)
            self.n1 = nn.BatchNorm2d(channels)
            self.c2 = nn.Conv2d(channels, channels, k, padding=p)
            self.n2 = nn.BatchNorm2d(channels)
            self.act = nn.SiLU()

        def forward(self, x):
            r = x
            x = self.act(self.n1(self.c1(x)))
            x = self.act(self.n2(self.c2(x)))
            return x + r

    class PhysicsProbeHead(nn.Module):

        def __init__(self):
            super().__init__()
            # 2*in_dim from embeddings + 1 channel from BPP matrix
            self.proj = nn.Linear(2 * in_dim + 1, hidden)
            self.blocks = nn.ModuleList(
                [ConvBlock(hidden, kernel) for _ in range(n_blocks)]
            )
            self.out = nn.Conv2d(hidden, 1, kernel, padding="same")

        def forward(self, emb, bpp):
            # emb: (B, L, D), bpp: (B, L, L)
            b, L, D = emb.shape
            left = emb.unsqueeze(2).expand(b, L, L, D)
            right = emb.unsqueeze(1).expand(b, L, L, D)
            phys = bpp.unsqueeze(-1)  # (b, L, L, 1)

            feat = torch.cat([left, right, phys], -1)  # (b, L, L, 2D+1)
            x = self.proj(feat).permute(0, 3, 1, 2)  # (b, hidden, L, L)
            for blk in self.blocks:
                x = blk(x)
            x = self.out(x)
            x = x.triu(1)
            x = x + x.transpose(-1, -2)
            return x.squeeze(1)  # (B, L, L) logits

    return PhysicsProbeHead()


def prep_examples_physics(
    rows, embed_fn, max_len, seed, min_sep, name, zero_embeddings=False
):
    import torch

    rng = random.Random(seed)
    exs = []
    t0 = time.time()
    print(
        f"  [{name}] precomputing embeddings + physics BPP for {len(rows)} seqs ...",
        flush=True,
    )

    for k, r in enumerate(rows):
        seq = r["sequence"]
        L = len(seq)
        if L < min_sep + 1:
            continue
        pairs = {(i, j) for (i, j) in B.db_to_pairs(r["secondary_structure"]) if j - i >= min_sep}
        tgt = np.zeros((L, L), dtype=np.float32)
        for i, j in pairs:
            tgt[i, j] = 1.0
            tgt[j, i] = 1.0


        if L > max_len:
            start = rng.randint(0, L - max_len)
            end = start + max_len
            seq = seq[start:end]
            tgt = tgt[start:end, start:end]
            L = len(seq)

        if zero_embeddings:
            # For Arm A (physics-only baseline), zero out embeddings
            emb_tensor = torch.zeros((1, L, 768), dtype=torch.float32)
        else:
            import torch as _torch
            with _torch.no_grad():
                emb = embed_fn(seq)
            emb_tensor = (emb if isinstance(emb, torch.Tensor) else torch.from_numpy(emb)).unsqueeze(0).float()



        # Extract ViennaRNA Base-Pair Probability matrix
        v_bpp = pf.bpp_matrix(seq, backend="vienna")
        bpp_tensor = torch.from_numpy(v_bpp).unsqueeze(0).float()

        exs.append((emb_tensor, bpp_tensor, tgt, L, r.get("family", "v")))

        if (k + 1) % 2000 == 0:
            print(
                f"  [{name}] embedded {k+1}/{len(rows)} ({(time.time()-t0)/60:.1f}m)",
                flush=True,
            )

    print(
        f"  [{name}] {len(exs)} usable examples ({(time.time()-t0)/60:.1f}m)",
        flush=True,
    )
    return exs


def eval_dev_physics(
    head,
    dev_exs,
    device,
    tau=0.1,
    min_sep=B.MIN_SEP,
    select_metric="macro",
):
    import torch

    head.eval()
    rows = []
    with torch.no_grad():
        for ex in dev_exs:
            emb, bpp, tgt, L, fam = ex[0], ex[1], ex[2], ex[3], ex[4]
            logits = head(emb.to(device), bpp.to(device))[0]
            cm = torch.sigmoid(logits).float().cpu().numpy()
            cm = (cm + cm.T) / 2.0
            gt = {
                (int(i), int(j))
                for i, j in zip(*np.where(np.triu(tgt, min_sep) > 0.5))
            }
            pred = B.pairs_deployed(cm, tau, min_sep=min_sep)
            rows.append(
                {
                    "dataset": "v",
                    "tier": "v",
                    "family": fam,
                    "greedy": B.metrics(pred, gt, L),
                }
            )
    if not rows:
        return 0.0
    agg = B.aggregate(rows, "greedy")["overall"]
    return agg["macro_f1"] if select_metric == "macro" else agg["micro_f1"]


def main():
    import torch
    from torch import nn

    ap = argparse.ArgumentParser()
    ap.add_argument("--dev-ids-file", default="")
    ap.add_argument(
        "--select-metric", default="macro", choices=["micro", "macro"]
    )
    ap.add_argument("--embedder", default="dgrna", choices=list(C.EMBEDDERS))
    ap.add_argument("--tiers", default="short,medium")
    ap.add_argument("--max-len", type=int, default=320)
    ap.add_argument("--train-n", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--pos-weight", type=float, default=30.0)
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--blocks", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    ap.add_argument(
        "--zero-embeddings",
        action="store_true",
        help="Arm A (physics-only falsifier): zero out DGRNA embeddings",
    )
    ap.add_argument("--split-file", default="")
    ap.add_argument("--extra-train-file", default="")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    seed_everything(args.seed, torch)
    out_path = args.out or os.path.join(
        HERE, f"probe_physics_s{args.seed}.pt"
    )
    tiers = set(args.tiers.split(","))

    rows = []
    for dn in ["multimolecule/archiveii", "multimolecule/rnastralign"]:
        ds = load_dataset(dn)
        sp = "test" if "test" in ds else list(ds.keys())[0]
        short = dn.split("/")[-1]
        for e in ds[sp]:
            seq = C._norm(e["sequence"])
            if B.tier_of(len(seq)) in tiers:
                rows.append(
                    {
                        "id": e["id"],
                        "sequence": seq,
                        "secondary_structure": e["secondary_structure"],
                        "dataset": short,
                        "family": e.get("family", "unknown"),
                    }
                )

    if args.extra_train_file and os.path.exists(args.extra_train_file):
        extra = json.load(open(args.extra_train_file))
        for r in extra:
            if B.tier_of(len(r["sequence"])) in tiers:
                rows.append(
                    {
                        "id": r["id"],
                        "sequence": C._norm(r["sequence"]),
                        "secondary_structure": r["secondary_structure"],
                        "dataset": "bprna_rfam",
                        "family": r.get("family", "bprna_extra"),
                    }
                )


    # Dedup by ID
    by_id = {}
    for r in rows:
        if r["id"] not in by_id:
            by_id[r["id"]] = r
    rows = list(by_id.values())

    test_ids = set()
    if args.split_file and os.path.exists(args.split_file):
        sp = json.load(open(args.split_file))
        test_ids = set(sp.get("test_ids", []))
        train_pool = [r for r in rows if r["id"] not in test_ids]
    else:
        train_pool = rows

    dev_ids = set()
    if args.dev_ids_file and os.path.exists(args.dev_ids_file):
        ddata = json.load(open(args.dev_ids_file))

        dev_ids = set(
            ddata.get("val_ids", ddata) if isinstance(ddata, dict) else ddata
        )
        val_rows = [r for r in train_pool if r["id"] in dev_ids]
        train_rows = [r for r in train_pool if r["id"] not in dev_ids]
    else:
        rng = random.Random(args.seed)
        rng.shuffle(train_pool)
        val_rows = train_pool[:200]
        train_rows = train_pool[200:]

    if args.train_n > 0:
        train_rows = train_rows[: args.train_n]

    print(
        f"[stageC-train] train={len(train_rows)} val={len(val_rows)} seed={args.seed}",
        flush=True,
    )

    uf = B.load_engine(
        os.path.abspath(os.path.join(HERE, "..", "src", "ultrafold", "Ultrafold.py"))
    )
    embed, dim = C.EMBEDDERS[args.embedder](uf, args.device)

    train_ex = prep_examples_physics(
        train_rows,
        embed,
        args.max_len,
        args.seed,
        B.MIN_SEP,
        "train",
        zero_embeddings=args.zero_embeddings,
    )
    val_ex = prep_examples_physics(
        val_rows,
        embed,
        args.max_len,
        args.seed + 7,
        B.MIN_SEP,
        "val",
        zero_embeddings=args.zero_embeddings,
    )

    head = build_physics_probe_head(
        dim, hidden=args.hidden, n_blocks=args.blocks
    ).to(args.device)
    opt = torch.optim.Adam(head.parameters(), lr=args.lr)
    pos_w = torch.tensor(args.pos_weight, device=args.device)
    bce = nn.BCEWithLogitsLoss(pos_weight=pos_w)

    best_sel, best_state = -1.0, None

    for epoch in range(args.epochs):
        head.train()
        t0 = time.time()
        tr_loss = 0.0
        indices = list(range(len(train_ex)))
        random.Random(args.seed + epoch).shuffle(indices)

        for idx in indices:
            emb, bpp, tgt, L, _ = train_ex[idx]
            opt.zero_grad()
            logits = head(emb.to(args.device), bpp.to(args.device))[0]
            tgt_t = torch.from_numpy(tgt).float().to(args.device)
            mask = (
                torch.triu(
                    torch.ones(L, L, device=args.device), diagonal=B.MIN_SEP
                )
                > 0.5
            )
            loss = bce(logits[mask], tgt_t[mask])
            loss.backward()
            opt.step()
            tr_loss += loss.item()

        tr_loss /= max(1, len(indices))
        val_score = eval_dev_physics(
            head, val_ex, args.device, select_metric=args.select_metric
        )
        print(
            f"[epoch {epoch:2d}] loss={tr_loss:.4f} val_score={val_score:.4f} ({time.time()-t0:.1f}s)",
            flush=True,
        )

        if val_score > best_sel:
            best_sel = val_score
            best_state = {k: v.cpu() for k, v in head.state_dict().items()}
            torch.save(best_state, out_path)
            meta = {
                "val_score": best_sel,
                "epoch": epoch,
                "seed": args.seed,
                "zero_embeddings": args.zero_embeddings,
            }
            with open(out_path + ".json", "w") as f:
                json.dump(meta, f, indent=2)

    print(
        f"[saved] Stage C model -> {out_path} (best val {best_sel:.4f})",
        flush=True,
    )


def build_physics_msa_probe_head(
    in_dim: int, hidden: int = 128, n_blocks: int = 4, kernel: int = 5
):
    import torch
    from torch import nn

    class ConvBlock(nn.Module):
        def __init__(self, channels, k):
            super().__init__()
            p = k // 2
            self.c1 = nn.Conv2d(channels, channels, k, padding=p)
            self.n1 = nn.BatchNorm2d(channels)
            self.c2 = nn.Conv2d(channels, channels, k, padding=p)
            self.n2 = nn.BatchNorm2d(channels)
            self.act = nn.SiLU()

        def forward(self, x):
            r = x
            x = self.act(self.n1(self.c1(x)))
            x = self.act(self.n2(self.c2(x)))
            return x + r

    class PhysicsMSAProbeHead(nn.Module):
        def __init__(self):
            super().__init__()
            # 2*in_dim from embeddings + 1 channel from BPP + 1 channel from MSA APC MI matrix
            self.proj = nn.Linear(2 * in_dim + 2, hidden)
            self.blocks = nn.ModuleList(
                [ConvBlock(hidden, kernel) for _ in range(n_blocks)]
            )
            self.out = nn.Conv2d(hidden, 1, kernel, padding="same")

        def forward(self, emb, bpp, msa):
            # emb: (B, L, D), bpp: (B, L, L), msa: (B, L, L)
            b, L, D = emb.shape
            left = emb.unsqueeze(2).expand(b, L, L, D)
            right = emb.unsqueeze(1).expand(b, L, L, D)
            phys = bpp.unsqueeze(-1)  # (b, L, L, 1)
            evomsa = msa.unsqueeze(-1)  # (b, L, L, 1)

            feat = torch.cat([left, right, phys, evomsa], -1)  # (b, L, L, 2D+2)
            x = self.proj(feat).permute(0, 3, 1, 2)  # (b, hidden, L, L)
            for blk in self.blocks:
                x = blk(x)
            x = self.out(x)
            x = x.triu(1)
            x = x + x.transpose(-1, -2)
            return x.squeeze(1)  # (B, L, L) logits

    return PhysicsMSAProbeHead()


def build_physics_shape_probe_head(
    in_dim: int, hidden: int = 128, n_blocks: int = 4, kernel: int = 5
):
    import torch
    from torch import nn

    class ConvBlock(nn.Module):
        def __init__(self, channels, k):
            super().__init__()
            p = k // 2
            self.c1 = nn.Conv2d(channels, channels, k, padding=p)
            self.n1 = nn.BatchNorm2d(channels)
            self.c2 = nn.Conv2d(channels, channels, k, padding=p)
            self.n2 = nn.BatchNorm2d(channels)
            self.act = nn.SiLU()

        def forward(self, x):
            r = x
            x = self.act(self.n1(self.c1(x)))
            x = self.act(self.n2(self.c2(x)))
            return x + r

    class PhysicsSHAPEProbeHead(nn.Module):
        def __init__(self):
            super().__init__()
            # 2*in_dim from embeddings + 1 channel from BPP + 1 channel from 2D SHAPE reactivity matrix
            self.proj = nn.Linear(2 * in_dim + 2, hidden)
            self.blocks = nn.ModuleList(
                [ConvBlock(hidden, kernel) for _ in range(n_blocks)]
            )
            self.out = nn.Conv2d(hidden, 1, kernel, padding="same")

        def forward(self, emb, bpp, shape_mat):
            # emb: (B, L, D), bpp: (B, L, L), shape_mat: (B, L, L)
            b, L, D = emb.shape
            left = emb.unsqueeze(2).expand(b, L, L, D)
            right = emb.unsqueeze(1).expand(b, L, L, D)
            phys = bpp.unsqueeze(-1)  # (b, L, L, 1)
            sh = shape_mat.unsqueeze(-1)  # (b, L, L, 1)

            feat = torch.cat([left, right, phys, sh], -1)  # (b, L, L, 2D+2)
            x = self.proj(feat).permute(0, 3, 1, 2)  # (b, hidden, L, L)
            for blk in self.blocks:
                x = blk(x)
            x = self.out(x)
            x = x.triu(1)
            x = x + x.transpose(-1, -2)
            return x.squeeze(1)  # (B, L, L) logits

    return PhysicsSHAPEProbeHead()


def build_multi_engine_probe_head(
    in_dim: int, hidden: int = 128, n_blocks: int = 4, kernel: int = 5
):
    import torch
    from torch import nn

    class ConvBlock(nn.Module):
        def __init__(self, channels, k):
            super().__init__()
            p = k // 2
            self.c1 = nn.Conv2d(channels, channels, k, padding=p)
            self.n1 = nn.BatchNorm2d(channels)
            self.c2 = nn.Conv2d(channels, channels, k, padding=p)
            self.n2 = nn.BatchNorm2d(channels)
            self.act = nn.SiLU()

        def forward(self, x):
            r = x
            x = self.act(self.n1(self.c1(x)))
            x = self.act(self.n2(self.c2(x)))
            return x + r

    class MultiEngineProbeHead(nn.Module):
        def __init__(self):
            super().__init__()
            # 2*in_dim (embeddings) + 1 (Vienna BPP) + 1 (SHAPE) + 1 (EternaFold BPP)
            self.proj = nn.Linear(2 * in_dim + 3, hidden)
            self.blocks = nn.ModuleList(
                [ConvBlock(hidden, kernel) for _ in range(n_blocks)]
            )
            self.out = nn.Conv2d(hidden, 1, kernel, padding="same")

        def forward(self, emb, bpp, shape_mat, ef_bpp):
            # emb: (B, L, D), bpp: (B, L, L), shape_mat: (B, L, L), ef_bpp: (B, L, L)
            b, L, D = emb.shape
            left = emb.unsqueeze(2).expand(b, L, L, D)
            right = emb.unsqueeze(1).expand(b, L, L, D)
            phys = bpp.unsqueeze(-1)  # (b, L, L, 1)
            sh = shape_mat.unsqueeze(-1)  # (b, L, L, 1)
            ef = ef_bpp.unsqueeze(-1)  # (b, L, L, 1)

            feat = torch.cat([left, right, phys, sh, ef], -1)  # (b, L, L, 2D+3)
            x = self.proj(feat).permute(0, 3, 1, 2)  # (b, hidden, L, L)
            for blk in self.blocks:
                x = blk(x)
            x = self.out(x)
            x = x.triu(1)
            x = x + x.transpose(-1, -2)
            return x.squeeze(1)  # (B, L, L) logits

    return MultiEngineProbeHead()


def build_log_residual_multi_engine_probe_head(
    in_dim: int, hidden: int = 128, n_blocks: int = 4, kernel: int = 5, min_sep: int = 4
):
    import torch
    from torch import nn

    class ConvBlock(nn.Module):
        def __init__(self, channels, k):
            super().__init__()
            p = k // 2
            self.c1 = nn.Conv2d(channels, channels, k, padding=p)
            self.n1 = nn.BatchNorm2d(channels)
            self.c2 = nn.Conv2d(channels, channels, k, padding=p)
            self.n2 = nn.BatchNorm2d(channels)
            self.act = nn.SiLU()

        def forward(self, x):
            r = x
            x = self.act(self.n1(self.c1(x)))
            x = self.act(self.n2(self.c2(x)))
            return x + r

    class LogResidualMultiEngineProbeHead(nn.Module):
        def __init__(self):
            super().__init__()
            # 2*in_dim (embeddings) + 1 (SHAPE) + 1 (log_vienna) + 1 (log_eterna) = 2*in_dim + 3
            self.proj = nn.Linear(2 * in_dim + 3, hidden)
            self.blocks = nn.ModuleList(
                [ConvBlock(hidden, kernel) for _ in range(n_blocks)]
            )
            self.out = nn.Conv2d(hidden, 1, kernel, padding="same")
            
            # Learnable temperature multipliers initialized to 1.0
            self.w_vienna = nn.Parameter(torch.tensor(1.0, dtype=torch.float32))
            self.w_eterna = nn.Parameter(torch.tensor(1.0, dtype=torch.float32))

        def forward(self, emb, bpp_vienna, shape_mat, bpp_eterna, eps: float = 1e-4):
            # emb: (B, L, D), bpp_vienna: (B, L, L), shape_mat: (B, L, L), bpp_eterna: (B, L, L)
            b, L, D = emb.shape
            left = emb.unsqueeze(2).expand(b, L, L, D)
            right = emb.unsqueeze(1).expand(b, L, L, D)
            sh = shape_mat.unsqueeze(-1)  # (b, L, L, 1)

            # Compute log-transformed physics priors safely
            p_v = torch.clamp(bpp_vienna, min=eps, max=1.0 - eps)
            p_e = torch.clamp(bpp_eterna, min=eps, max=1.0 - eps)
            
            log_vienna = torch.log(p_v).unsqueeze(-1)  # (b, L, L, 1)
            log_eterna = torch.log(p_e).unsqueeze(-1)  # (b, L, L, 1)

            # Variation 2 (Channel-Level Insertion): Pass embeddings + SHAPE + log-physics through CNN
            feat = torch.cat([left, right, sh, log_vienna, log_eterna], -1)  # (b, L, L, 2D+3)
            x = self.proj(feat).permute(0, 3, 1, 2)  # (b, hidden, L, L)
            for blk in self.blocks:
                x = blk(x)
            l_neural = self.out(x).squeeze(1)  # (b, L, L)
            
            # Variation 1 (Logit-Level Residual Shortcut): Add direct logit shortcut with learnable multipliers
            logits = l_neural + (self.w_vienna * log_vienna.squeeze(-1)) + (self.w_eterna * log_eterna.squeeze(-1))
            
            logits = torch.triu(logits, diagonal=min_sep)
            logits = logits + logits.transpose(-1, -2)
            return logits  # (B, L, L) logits

    return LogResidualMultiEngineProbeHead()





if __name__ == "__main__":
    main()
