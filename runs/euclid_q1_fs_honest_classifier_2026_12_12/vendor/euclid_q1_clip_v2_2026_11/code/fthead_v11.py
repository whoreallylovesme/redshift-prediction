"""fthead_v11.py = fthead_v10.py + --zval N: validation = N objects drawn uniformly in log(1+z) (12 bins on 0 < z < 3, fixed split seed
20261106, the same for every model seed) from ALL F/S labels (F TRAIN, F VALID, deep sets); the rest, including the remaining
F VALID rows, is trained on. Per-epoch monitoring uses this set. F and S may be used in any form; N never.
Based on: fthead_v10.py = fthead_v9.py + deep set "hos": the 387 SDSS labels in EDF-S (HO rows with field_code 2), native DECam tables
(no translated rows exist for them, as for the HO-F SDSS rows). F and S may be used for training in any form; N never.
Based on: fthead_v9.py = fthead_v8.py + --ext-set NAME H5 PHZ (repeatable): extra prediction-only packets, e.g. the sealed HETDEX h6 packet.
Based on: fthead_v8.py = fthead_v7.py + --tta (bins head: mean softmax over the 8 exact D4 transforms at prediction) + --load-state (no training:
load a saved fthead_v7 state of the same recipe and only predict).
Based on: fthead_v7.py = fthead_v6.py + --cdfs-split (train only on CDFS rows of the split's train half) + --proxy-table (round-6 PX-CDFS proxy:
predict the held-out CDFS rows minus anything trained, natively as cdfsB_nat and with the label-free translated tables as cdfsB_tr).
Based on: fthead_v6.py = fthead_bins.py + --u-dropout P (training only: per batch and row, hide CFIS u slot 4 via C.masked) + --tag-note.
Based on: fthead_bins.py = fthead_pure.py + --bins (categorical head over 200 log1p z bins, soft-target cross-entropy; Treyer+24).
fthead_pure.py = fthead_clean.py + --z-reweight (pure-ML experiments without templates, 2026-11-05).
F-only fine-tune of an image+table encoder with a Laplace head; Euclid-only table (VIS/Y/J/H) as in V1.
head=anchor: log1p z = log1p(PHZ_MEDIAN) + mu (V1 HET-L recipe); head=free: log1p z = mu (no Phosphoros input).
Optional extra per-object features (e.g. out-of-fold CapsNet outputs) are concatenated before the head.
Training reads only F TRAIN labels; F VALID labels are read for monitoring. All other sets are predicted without labels."""
import argparse
import json
import sys
import time
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parent))
import v2common as C  # noqa: E402
from v2common import pilot  # noqa: E402

S_MIN, S_MAX, S_INIT = -7.0, 1.0, float(np.log(0.03))
KEYS = ("image", "image_available", "table_values", "table_mask", "table_available")
U_SLOT, U_BAND = 4, "U_EXT_MEGACAM"
PHZ = C.WR / "mesh_v1/phz_lookup.npz"
SETS = {  # name: (h5 path, phz lookup)
    "nb": (C.FULL / "h5_nb/nb.h5", PHZ),
    "ho": (C.FULL / "h5_ho/ho.h5", C.WR / "mesh_v1/phz_ho.npz"),
    "d2": (C.FULL / "h5_d2/d2.h5", C.WR / "spe_v1/d2/phz_d2.npz"),
    "d3": (C.FULL / "h5_d3/d3.h5", C.WR / "spe_v1/d3/phz_d3.npz"),
    "d4": (C.FULL / "h5_d4/d4.h5", C.WR / "spe_v1/d4/phz_d4.npz"),
    "d5": (C.FULL / "h5_d5/d5.h5", C.WR / "spe_v1/d5/phz_d5.npz"),
}


def phz_features(ids, ph, pmap, fill):
    k = np.array([pmap.get(int(o), -1) for o in ids])
    med = np.where(k >= 0, ph["PHZ_MEDIAN"].reshape(-1)[np.maximum(k, 0)], np.nan).astype(np.float64)
    mode = np.where(k >= 0, ph["PHZ_MODE_1"].reshape(-1)[np.maximum(k, 0)], np.nan).astype(np.float64)
    i70 = ph["PHZ_70_INT"].reshape(len(ph["object_id"]), -1)[np.maximum(k, 0)]
    width = np.where(k >= 0, i70[:, -1] - i70[:, 0], np.nan).astype(np.float64)
    ok = (k >= 0) & np.isfinite(med) & (med >= 0) & np.isfinite(mode) & np.isfinite(width)
    med, mode, width = np.where(ok, med, fill[0]), np.where(ok, mode, fill[1]), np.where(ok, width, fill[2])
    base = np.log1p(med)
    feat = np.stack([base, np.log1p(np.clip(mode, 0, None)), np.log1p(np.clip(width, 0, None)), ok.astype(np.float64)], 1)
    return base, feat, ok


EXT = None


def ext_features(ids):
    """Extra official-PHZ columns (no labels): log1p widths 90/95, mode-1 area, log1p chi2, flags==0, PDF quantiles 10/25/75/90 (log1p z)."""
    pm = EXT["pos"]
    k = np.array([pm.get(int(o), -1) for o in ids])
    kk = np.maximum(k, 0)
    ok = k >= 0
    i90, i95 = EXT["PHZ_90_INT"].reshape(len(EXT["object_id"]), -1)[kk], EXT["PHZ_95_INT"].reshape(len(EXT["object_id"]), -1)[kk]
    cols = [np.log1p(np.clip(i90[:, -1] - i90[:, 0], 0, None)), np.log1p(np.clip(i95[:, -1] - i95[:, 0], 0, None)),
            EXT["PHZ_MODE_1_AREA"].reshape(-1)[kk].astype(np.float64), np.log1p(np.clip(EXT["BEST_CHI2"].reshape(-1)[kk].astype(np.float64), 0, 1e6)),
            (EXT["PHZ_FLAGS"].reshape(-1)[kk] == 0).astype(np.float64)]
    cdf = np.cumsum(EXT["PDF"][kk], 1)
    cdf = cdf / np.maximum(cdf[:, -1:], 1e-12)
    for q in (.10, .25, .75, .90):
        cols.append(np.log1p(EXT["GRID"][np.clip((cdf >= q).argmax(1), 0, len(EXT["GRID"]) - 1)]))
    x = np.stack(cols, 1)
    good = ok & np.isfinite(x).all(1)
    fillv = EXT["fill"]
    return np.where(good[:, None], x, fillv[None, :])


NBIN, LMAX = 200, float(np.log1p(6.0))
EDGES = np.linspace(0.0, LMAX, NBIN + 1)
CENTRES = 0.5 * (EDGES[1:] + EDGES[:-1])


def soft_target(lz):
    x = np.clip((lz - CENTRES[0]) / (CENTRES[1] - CENTRES[0]), 0, NBIN - 1 - 1e-6)
    lo = np.floor(x).astype(int)
    w = x - lo
    t = np.zeros((len(lz), NBIN), np.float32)
    t[np.arange(len(lz)), lo] = 1 - w
    t[np.arange(len(lz)), lo + 1] = w
    return t


def bin_summary(p):
    cdf = np.cumsum(p, 1)

    def q(level):
        k = (cdf >= level).argmax(1)
        prev = np.where(k > 0, cdf[np.arange(len(p)), k - 1], 0.0)
        frac = (level - prev) / np.maximum(p[np.arange(len(p)), k], 1e-12)
        return EDGES[k] + frac * (EDGES[1] - EDGES[0])
    med, lo, hi = q(.5), q(.16), q(.84)
    return med, np.log(np.maximum((hi - lo) / 2, 1e-3))


class BinNet(nn.Module):
    def __init__(self, it, n_side):
        super().__init__()
        self.it = it
        self.head = C.photoz_head(2 * C.FEATURE_DIM + 2 + n_side)
        self.head[-1] = nn.Linear(128, NBIN)

    def forward(self, side, **kw):
        enc = self.it.encode(**kw)
        parts = [enc.image.features, enc.table.features, enc.image.available[:, None].float(), enc.table.available[:, None].float()]
        if side is not None:
            parts.append(side)
        return self.head(torch.cat(parts, 1))


class LaplaceNet(nn.Module):
    def __init__(self, it, n_side):
        super().__init__()
        self.it = it
        self.head = C.photoz_head(2 * C.FEATURE_DIM + 2 + n_side)
        last = nn.Linear(128, 2)
        with torch.no_grad():
            last.weight[1].zero_()
            last.bias[1].fill_(S_INIT)
        self.head[-1] = last

    def forward(self, side, **kw):
        enc = self.it.encode(**kw)
        parts = [enc.image.features, enc.table.features, enc.image.available[:, None].float(), enc.table.available[:, None].float()]
        if side is not None:
            parts.append(side)
        o = self.head(torch.cat(parts, 1))
        return o[:, 0], o[:, 1].clamp(S_MIN, S_MAX)


def load_extra(paths, ids):
    """npz with object_id + feat (n,k); every requested id must be present (OOF for F TRAIN by construction)."""
    cols = []
    for p in paths:
        d = np.load(p)
        pos = {int(o): i for i, o in enumerate(d["object_id"])}
        idx = np.array([pos.get(int(o), -1) for o in ids])
        C.check((idx >= 0).all(), f"extra features cover all rows: {p}")
        cols.append(d["feat"][idx].astype(np.float64))
    return np.concatenate(cols, 1) if cols else None


def load_extra_union(paths, ids):
    """Several npz files with the same columns (object_id, feat): union of rows; every id must be covered."""
    pos, feats = {}, []
    for j, p in enumerate(paths):
        d = np.load(p)
        feats.append(d["feat"].astype(np.float64))
        for i, o in enumerate(d["object_id"]):
            pos.setdefault(int(o), (j, i))
    miss = [o for o in ids if int(o) not in pos]
    C.check(not miss, f"extra features cover all rows ({len(miss)} missing)")
    return np.stack([feats[pos[int(o)][0]][pos[int(o)][1]] for o in ids])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--init", required=True, help="random | v1:<dir with clip_state.pt> | v2:<dir>")
    ap.add_argument("--head", choices=("anchor", "free"), required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--ft-sigma-max", type=float, default=0.0)
    ap.add_argument("--extra-train", nargs="*", default=[], help="npz OOF features for F TRAIN/VALID rows")
    ap.add_argument("--extra-pred", nargs="*", default=[], help="npz features for prediction sets (same columns)")
    ap.add_argument("--mem-frac", type=float, default=0.2)
    ap.add_argument("--anchor", choices=("phz", "ppub", "both"), default="phz", help="anchor for head=anchor: official PHZ, public Phosphoros rerun, or their log1p mean")
    ap.add_argument("--ppub-dir", default=str(C.E / "ppub_eval"))
    ap.add_argument("--phz-ext", default="", help="phz_ext.npz path: add extended official-PHZ features to the anchor side")
    ap.add_argument("--table-override", nargs="*", default=[], help="translated npz files (object_id, table_values, table_mask, table_available) replacing F/deep training+valid tables")
    ap.add_argument("--bands", choices=("euclid", "all"), default="euclid", help="table bands used: Euclid-only (default) or all 14 slots")
    ap.add_argument("--synthetic", default="", help="npz of template-synthetic table-only rows (free head only)")
    ap.add_argument("--synthetic-n", type=int, default=15000)
    ap.add_argument("--bins", action="store_true", help="categorical head over log1p z bins instead of the Laplace head (free head only)")
    ap.add_argument("--z-reweight", type=float, default=0.0, help="weight training rows by (density of log1p z)^-power (flat prior at 1.0), mean 1, max 10; F labels only")
    ap.add_argument("--extra-h5", default="", help="extra training packet (non-N labels, e.g. Euclid SPE in F/S)")
    ap.add_argument("--extra-labels", default="", help="parquet object_id + spe_z for --extra-h5")
    ap.add_argument("--extra-euclid-only", action="store_true", help="mask ground slots (4..13) of the extra rows")
    ap.add_argument("--drop-slots", type=int, nargs="*", default=[], help="table slots masked in training AND prediction (e.g. 4 9 = u bands)")
    ap.add_argument("--zval", type=int, default=0, help="z-uniform validation of this size from all F/S labels (replaces F VALID)")
    ap.add_argument("--deep", default="", help="comma list of extra F/S training labels: cdfs,muse,hos")
    ap.add_argument("--u-dropout", type=float, default=0.0, help="training only: P(hide CFIS u slot 4) per row and batch")
    ap.add_argument("--tag-note", default="", help="free-text note stored in the meta json")
    ap.add_argument("--cdfs-split", default="", help="npz with train_ids / proxy_ids: deep CDFS rows restricted to train_ids, proxy rows predicted")
    ap.add_argument("--ext-set", nargs=3, action="append", default=[], metavar=("NAME", "H5", "PHZ"), help="extra prediction-only packet")
    ap.add_argument("--tta", action="store_true", help="bins head: average softmax over the 8 D4 transforms at prediction")
    ap.add_argument("--load-state", default="", help="skip training, load this fthead_v7 state (same recipe/args) and predict")
    ap.add_argument("--proxy-table", default="", help="label-free translated_CDFS.npz used for the cdfsB_tr rendering of the proxy rows")
    a = ap.parse_args()
    C.check(0.0 <= a.u_dropout <= 1.0, "u-dropout probability in [0, 1]")
    out_dir = C.E / "ft" / a.tag
    out_dir.mkdir(parents=True, exist_ok=True)
    name = f"{a.tag}_{a.seed}"
    C.check(not (out_dir / f"{name}.json").exists(), "exclusive output")
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.cuda.set_per_process_memory_fraction(a.mem_frac)
    device = torch.device("cuda:0")
    start = time.monotonic()
    packet = C.Packet(C.PILOT / "h5/dataset.h5")
    ti, vi, ni = packet.indices["train"], packet.indices["valid"], packet.indices["test"]
    zt, zv = packet.z["train"].astype(np.float64), packet.z["valid"].astype(np.float64)
    mem = pilot.Memory(packet, np.unique(np.r_[ti, vi, ni]))
    ph = np.load(PHZ)
    pmap = {int(o): i for i, o in enumerate(ph["object_id"])}
    k_t = np.array([pmap.get(int(o), -1) for o in packet.ids[ti]])
    good = k_t >= 0
    i70t = ph["PHZ_70_INT"].reshape(len(ph["object_id"]), -1)[k_t[good]]
    fill = (float(np.nanmedian(ph["PHZ_MEDIAN"].reshape(-1)[k_t[good]])), float(np.nanmedian(ph["PHZ_MODE_1"].reshape(-1)[k_t[good]])),
            float(np.nanmedian(i70t[:, -1] - i70t[:, 0])))
    sides = {}
    global EXT
    if a.phz_ext:
        C.check(a.head == "anchor", "extended PHZ features only for the anchor head")
        e = np.load(a.phz_ext)
        EXT = {k: e[k] for k in e.files if k != "PHZ_PDF"}
        EXT["PDF"] = e["PHZ_PDF"].astype(np.float32)
        EXT["GRID"] = np.linspace(0, 6, EXT["PDF"].shape[1])
        EXT["pos"] = {int(o): i for i, o in enumerate(EXT["object_id"])}
        EXT["fill"] = np.zeros(9)
        EXT["fill"] = np.nanmedian(ext_features(packet.ids[ti]), 0)
    base_t, feat_t, _ = phz_features(packet.ids[ti], ph, pmap, fill)
    if a.phz_ext:
        feat_t = np.concatenate([feat_t, ext_features(packet.ids[ti])], 1)
    mu_f, sd_f = feat_t.mean(0), feat_t.std(0) + 1e-6
    for nm, rows in (("train", ti), ("valid", vi), ("north", ni)):
        b_, f_, ok_ = phz_features(packet.ids[rows], ph, pmap, fill)
        if a.phz_ext:
            f_ = np.concatenate([f_, ext_features(packet.ids[rows])], 1)
        sides[nm] = dict(ids=packet.ids[rows], base=b_, phz=(f_ - mu_f) / sd_f, phz_ok=ok_)
    ext = {}
    for nm, h5p, phzp in a.ext_set:
        C.check(nm not in SETS and nm not in ("train", "valid", "north"), "new ext-set name")
        SETS[nm] = (Path(h5p), Path(phzp))
    for nm, (h5p, phzp) in SETS.items():
        if not h5p.exists() or not phzp.exists():
            continue
        with h5py.File(h5p, "r") as h:
            ids = h["object_id"][:]
            data = {k: h[k][:] for k in KEYS}
        pp = np.load(phzp)
        b_, f_, ok_ = phz_features(ids, pp, {int(o): i for i, o in enumerate(pp["object_id"])}, fill)
        if a.phz_ext:
            f_ = np.concatenate([f_, ext_features(ids)], 1)
        sides[nm] = dict(ids=ids, base=b_, phz=(f_ - mu_f) / sd_f, phz_ok=ok_)
        ext[nm] = data
    owner = packet.f["owner_tile"][:]
    fvalid_tiles = np.unique(owner[vi])
    tstore = {k: mem.data[k][mem.pos[ti]] for k in KEYS}
    tz = zt.copy()
    t_base, t_phz = sides["train"]["base"].copy(), sides["train"]["phz"].copy()
    deep = [d for d in a.deep.split(",") if d]
    deep_extra = []
    extra_train_ids = []
    known = set(int(o) for o in packet.ids[np.r_[ti, vi]])
    deep_counts = {}
    for dn in deep:
        if dn == "cdfs":
            with h5py.File(C.FULL / "h5_cdfs/cdfs.h5", "r") as h:
                ids, tiles = h["object_id"][:], h["owner_tile"][:]
                data = {k: h[k][:] for k in KEYS}
            lab = pd.read_parquet(C.WR / "spe_v1/cdfs/cdfs_train.parquet").drop_duplicates("object_id").set_index("object_id")
            keep = np.isin(ids, lab.index.values)
            if a.cdfs_split:
                keep &= np.isin(ids, np.load(a.cdfs_split)["train_ids"])
            zz = np.full(len(ids), np.nan)
            zz[keep] = lab.loc[ids[keep]].z.to_numpy(np.float64)
            pp = np.load(C.WR / "spe_v1/cdfs/phz_cdfs.npz")
        elif dn in ("muse", "hos"):
            from eval_v2 import HONAT, HOREF
            with h5py.File(C.FULL / "h5_ho/ho.h5", "r") as h:
                ids, tiles = h["object_id"][:], h["owner_tile"][:]
                data = {k: h[k][:] for k in KEYS}
            nat = np.load(HONAT, allow_pickle=False)
            pos = {int(o): i for i, o in enumerate(nat["object_id"])}
            field = nat["field_code"][np.array([pos[int(o)] for o in ids])]
            ref = pd.read_parquet(HOREF).drop_duplicates("object_id").set_index("object_id").loc[ids]
            zz = ref.z_reference.to_numpy(float)
            ok = (ref.reference_status.to_numpy() == "valid_original_reference") & np.isfinite(zz) & ~ref.reference_outside_model_grid.to_numpy(bool)
            keep = ok & (field == (1 if dn == "muse" else 2))
            pp = np.load(C.WR / "mesh_v1/phz_ho.npz")
        else:
            raise ValueError("unknown deep set " + dn)
        keep = keep & np.isfinite(zz) & (zz >= 0) & ~np.isin(tiles, fvalid_tiles) & ~np.isin(ids, list(known))
        b_, f_, _ = phz_features(ids[keep], pp, {int(o): i for i, o in enumerate(pp["object_id"])}, fill)
        if a.phz_ext:
            f_ = np.concatenate([f_, ext_features(ids[keep])], 1)
        for k in KEYS:
            tstore[k] = np.concatenate([tstore[k], data[k][keep]])
        tz = np.r_[tz, zz[keep]]
        t_base, t_phz = np.r_[t_base, b_], np.r_[t_phz, (f_ - mu_f) / sd_f]
        if a.extra_train:
            deep_extra.append(load_extra_union(a.extra_pred, ids[keep]))
        known |= set(int(o) for o in ids[keep])
        extra_train_ids.append(ids[keep].astype(np.int64))
        deep_counts[dn] = int(keep.sum())
    if a.extra_h5:
        C.check(a.head == "free", "extra labels only with the free head")
        with h5py.File(a.extra_h5, "r") as h:
            ids, tiles, fc = h["object_id"][:], h["owner_tile"][:], h["field_code"][:]
            data = {k: h[k][:] for k in KEYS}
        C.check(np.isin(fc, [1, 2]).all(), "extra rows F/S only (never N)")
        lab = pd.read_parquet(a.extra_labels).drop_duplicates("object_id").set_index("object_id")
        zz = lab.reindex(ids).spe_z.to_numpy(np.float64)
        keep = np.isfinite(zz) & (zz > 0) & ~np.isin(tiles, fvalid_tiles) & ~np.isin(ids, list(known)) & data["image_available"]
        if a.extra_euclid_only:
            data["table_mask"][:, 4:] = False
            data["table_available"] = data["table_mask"].sum(1) >= 2
        for k in KEYS:
            tstore[k] = np.concatenate([tstore[k], data[k][keep].astype(tstore[k].dtype)])
        tz = np.r_[tz, zz[keep]]
        t_base = np.r_[t_base, np.zeros(int(keep.sum()))]
        t_phz = np.r_[t_phz, np.zeros((int(keep.sum()), t_phz.shape[1]))]
        extra_train_ids.append(ids[keep].astype(np.int64))
        known |= set(int(o) for o in ids[keep])
        deep_counts["extra"] = int(keep.sum())
    OV = {}
    if a.table_override:
        for f in a.table_override:
            d = np.load(f)
            st = d["status"] if "status" in d.files else np.zeros(len(d["object_id"]), np.uint8)
            for j, o in enumerate(d["object_id"]):
                if int(st[j]) == 0:
                    OV[int(o)] = (d["table_values"][j], d["table_mask"][j], bool(d["table_available"][j]))
        all_ids = np.concatenate([packet.ids[ti]] + extra_train_ids) if extra_train_ids else packet.ids[ti]
        C.check(len(all_ids) == len(tz), "override id alignment")
        hit = 0
        for j, o in enumerate(all_ids):
            v = OV.get(int(o))
            if v is not None:
                tstore["table_values"][j], tstore["table_mask"][j], tstore["table_available"][j] = v
                hit += 1
        pilot.log(phase="table_override", rows=int(len(all_ids)), replaced=hit)
    if a.synthetic:
        C.check(a.head == "free" and not a.extra_train, "synthetic rows only with the free head")
        sy = np.load(a.synthetic)
        pick = np.random.default_rng(a.seed + 777).permutation(len(sy["z"]))[:a.synthetic_n]
        ns = len(pick)
        add = dict(image=np.zeros((ns,) + tstore["image"].shape[1:], tstore["image"].dtype),
                   image_available=np.zeros(ns, bool), table_values=sy["table_values"][pick].astype(tstore["table_values"].dtype),
                   table_mask=sy["table_mask"][pick], table_available=sy["table_available"][pick])
        for k in KEYS:
            tstore[k] = np.concatenate([tstore[k], add[k].astype(tstore[k].dtype)])
        tz = np.r_[tz, sy["z"][pick]]
        t_base = np.r_[t_base, np.zeros(ns)]
        t_phz = np.r_[t_phz, np.zeros((ns, t_phz.shape[1]))]
        deep_counts["synthetic"] = ns
    zval = None
    if a.zval:
        C.check(a.head == "free" and a.bins and not a.extra_train and not a.synthetic, "zval split: free bins head, no extras/synthetic")
        vdat = {k: mem.data[k][mem.pos[vi]].copy() for k in KEYS}
        vids = packet.ids[vi]
        for j, o in enumerate(vids):
            v = OV.get(int(o))
            if v is not None:
                vdat["table_values"][j], vdat["table_mask"][j], vdat["table_available"][j] = v
        tids = np.concatenate([packet.ids[ti]] + extra_train_ids) if extra_train_ids else packet.ids[ti]
        C.check(len(tids) == len(tz), "zval id alignment")
        pids = np.r_[tids, vids]
        pool = {k: np.concatenate([tstore[k], vdat[k].astype(tstore[k].dtype)]) for k in KEYS}
        pz = np.r_[tz, zv]
        ry, rr = np.log1p(pz), np.random.default_rng(20261106)
        ed = np.linspace(0.0, np.log1p(3.0), 13)
        sel = [rr.choice(ix, min(a.zval // 12, int(0.15 * len(ix))), replace=False) for ix in (np.flatnonzero((ry >= lo) & (ry < hi)) for lo, hi in zip(ed[:-1], ed[1:]))]
        vm = np.zeros(len(pz), bool)
        vm[np.concatenate(sel)] = True
        tstore = {k: v[~vm] for k, v in pool.items()}
        tz = pz[~vm]
        t_base, t_phz = np.zeros(len(tz)), np.zeros((len(tz), t_phz.shape[1]))
        zval = pz[vm]
        ext["zval"] = {k: v[vm] for k, v in pool.items()}
        sides["zval"] = dict(ids=pids[vm], base=np.zeros(len(zval)), phz=np.zeros((len(zval), t_phz.shape[1])), phz_ok=np.zeros(len(zval), bool))
        deep_counts["zval"] = dict(n=int(vm.sum()), from_fvalid=int(vm[len(tids):].sum()), fvalid_into_train=int((~vm[len(tids):]).sum()),
                                   per_bin=[int(len(x)) for x in sel])
    pilot.log(phase="train_rows", f_train=int(len(ti)), deep=deep_counts, total=int(len(tz)))
    extra_mu = extra_sd = None
    if a.extra_train:
        xt = load_extra(a.extra_train, sides["train"]["ids"])
        extra_mu, extra_sd = xt.mean(0), xt.std(0) + 1e-6
        for nm in ("train", "valid"):
            sides[nm]["extra"] = (load_extra(a.extra_train, sides[nm]["ids"]) - extra_mu) / extra_sd
        for nm in list(sides):
            if nm not in ("train", "valid"):
                sides[nm]["extra"] = (load_extra_union(a.extra_pred, sides[nm]["ids"]) - extra_mu) / extra_sd

    if a.head == "anchor" and a.anchor != "phz":
        C.check(not a.phz_ext, "ppub anchor without phz-ext")
        pq = pd.concat([pd.read_parquet(f) for f in sorted(Path(a.ppub_dir).glob("*.parquet"))], ignore_index=True)
        pq = pq.drop_duplicates("object_id").set_index("object_id")
        for col in ("ppub_mode", "ppub_lo68", "ppub_hi68"):
            if col not in pq:
                pq[col] = np.nan

        def ppub_feat(ids):
            t = pq.reindex(ids)
            med, mode = t.ppub_median.to_numpy(float), t.ppub_mode.to_numpy(float)
            w = (t.ppub_hi68 - t.ppub_lo68).to_numpy(float)
            ok = np.isfinite(med) & (med >= 0)
            return med, mode, w, ok
        m_t, mo_t, w_t, ok_t = ppub_feat(sides["train"]["ids"])
        pfill = (float(np.nanmedian(m_t)), float(np.nanmedian(mo_t)), float(np.nanmedian(w_t)))

        def pp_side(ids, phz_base, phz_feat):
            med, mode, w, ok = ppub_feat(ids)
            med = np.where(ok, med, np.expm1(phz_base))
            mode = np.where(ok & np.isfinite(mode), mode, med)
            w = np.where(ok & np.isfinite(w), w, pfill[2])
            f = np.stack([np.log1p(med), np.log1p(np.clip(mode, 0, None)), np.log1p(np.clip(w, 0, None)), ok.astype(float)], 1)
            base = np.log1p(med) if a.anchor == "ppub" else 0.5 * (np.log1p(med) + phz_base)
            feat = f if a.anchor == "ppub" else np.concatenate([phz_feat, f], 1)
            return base, feat
        raw = {}
        for nm in list(sides):
            raw[nm] = pp_side(sides[nm]["ids"], sides[nm]["base"], sides[nm]["phz"])
        fmu, fsd = raw["train"][1].mean(0), raw["train"][1].std(0) + 1e-6
        for nm, (b_, f_) in raw.items():
            sides[nm]["base"], sides[nm]["phz"] = b_, (f_ - fmu) / fsd
        C.check(not deep, "ppub anchor with deep labels not wired")
        t_base, t_phz = sides["train"]["base"].copy(), sides["train"]["phz"].copy()
        pilot.log(phase="ppub_anchor", anchor=a.anchor, train_ppub_ok=float(ok_t.mean()))

    def side(nm, sl):
        parts = []
        if a.head == "anchor":
            parts.append(sides[nm]["phz"][sl])
        if "extra" in sides[nm]:
            parts.append(sides[nm]["extra"][sl])
        return torch.as_tensor(np.concatenate(parts, 1).astype("f4"), device=device) if parts else None

    n_side = ((4 + (9 if a.phz_ext else 0) + (4 if a.anchor == "both" else 0)) if a.head == "anchor" else 0) + (sides["train"]["extra"].shape[1] if "extra" in sides["train"] else 0)
    if a.init == "random":
        pilot.reset_rng(a.seed)
        it = C.ITNetwork()
    else:
        kind, path = a.init.split(":", 1)
        it = C.load_it_from_clip(Path(path) / "clip_state.pt", kind)
    pilot.reset_rng(a.seed + 9000)
    C.check(not a.bins or a.head == "free", "bins head only with the free head")
    model = (BinNet(it, n_side) if a.bins else LaplaceNet(it, n_side)).to(device)
    C.check(not a.tta or a.bins, "tta only with the bins head")
    if a.load_state:
        model.load_state_dict(torch.load(a.load_state, map_location=device), strict=True)
    pilot.reset_rng(a.seed + 3000)
    rng = np.random.default_rng(a.seed)
    gen = torch.Generator(device=device).manual_seed(a.seed + 4000)
    params = list(model.parameters())
    opt = torch.optim.AdamW(params, lr=pilot.LR, weight_decay=pilot.WD)
    yt = torch.as_tensor(np.log1p(tz).astype("f4"))
    wt = np.ones(len(tz))
    if a.z_reweight > 0:
        lz = np.log1p(tz)
        edges = np.linspace(0, lz.max() + 1e-9, 31)
        cnt = np.histogram(lz, edges)[0].astype(float)
        wt = np.maximum(cnt[np.clip(np.digitize(lz, edges) - 1, 0, 29)], 1.0) ** (-a.z_reweight)
        wt = np.minimum(wt / wt.mean(), 10.0)
        wt = wt / wt.mean()
        pilot.log(phase="z_reweight", power=a.z_reweight, w_min=float(wt.min()), w_max=float(wt.max()))
    wtt = torch.as_tensor(wt.astype("f4"))
    tgt = torch.as_tensor(soft_target(np.log1p(tz))) if a.bins else None
    base_tr = torch.as_tensor(t_base.astype("f4")) if a.head == "anchor" else torch.zeros(len(tz))
    sides["trainstore"] = dict(ids=np.zeros(len(tz), np.int64), base=t_base, phz=t_phz, phz_ok=np.ones(len(tz), bool))
    if "extra" in sides["train"]:
        sides["trainstore"]["extra"] = np.concatenate([sides["train"]["extra"]] + [(x - extra_mu) / extra_sd for x in deep_extra])
    keep_slots = (C.EUCLID if a.bands == "euclid" else np.ones(14, bool)).copy()
    keep_slots[a.drop_slots] = False
    if a.u_dropout > 0:
        C.check(json.loads(packet.f.attrs["bands_json"])[U_SLOT] == U_BAND, "u slot is CFIS u in the packet band order")
        C.check(bool(keep_slots[U_SLOT]), "u-dropout needs the u slot kept (--bands all, slot 4 not in --drop-slots)")
    u_seen = torch.zeros((), dtype=torch.int64, device=device)
    u_hidden = torch.zeros((), dtype=torch.int64, device=device)
    euclid = torch.as_tensor(keep_slots, device=device)
    descriptor = torch.as_tensor(packet.descriptor).to(device)
    deg = C.Degrader(device)

    def predict(nm, get, n):
        model.eval()
        mus, ss = [], []
        with torch.no_grad():
            for s in range(0, n, pilot.INFER_BATCH):
                e = min(n, s + pilot.INFER_BATCH)
                b = C.masked(get(s, e), euclid)
                if a.bins:
                    kw = {k: b[k] for k in C.IT_ARGS}
                    if a.tta:
                        acc = 0
                        for t_ in range(8):
                            code = torch.full((e - s,), t_, dtype=torch.long, device=device)
                            acc = acc + torch.softmax(model(side(nm, slice(s, e)), **dict(kw, image=C.d4(kw["image"], code))).float(), 1)
                        pr = (acc / 8).cpu().numpy()
                    else:
                        pr = torch.softmax(model(side(nm, slice(s, e)), **kw).float(), 1).cpu().numpy()
                    md, ls = bin_summary(pr)
                    mus.append(md)
                    ss.append(ls)
                    continue
                m, sc = model(side(nm, slice(s, e)), **{k: b[k] for k in C.IT_ARGS})
                mus.append(m.float().cpu().numpy())
                ss.append(sc.float().cpu().numpy())
        base = sides[nm]["base"] if a.head == "anchor" else np.zeros(n)
        return dict(base=np.asarray(base, np.float64), mu=np.concatenate(mus).astype(np.float64), s=np.concatenate(ss).astype(np.float64))

    def pk(rows):
        def get(s, e):
            b = mem.batch(rows[s:e], device, spectra=False)
            if OV:
                ids_ = packet.ids[rows[s:e]]
                for j, o in enumerate(ids_):
                    v = OV.get(int(o))
                    if v is not None:
                        b["table_values"][j] = torch.as_tensor(v[0], device=device)
                        b["table_mask"][j] = torch.as_tensor(v[1], device=device)
                        b["table_available"][j] = bool(v[2])
            return b
        return get

    def ex(data):
        def get(s, e):
            b = {k: torch.from_numpy(v[s:e]).to(device) for k, v in data.items()}
            b["table_descriptor"] = descriptor
            return b
        return get

    history = []
    for epoch in range(1, (0 if a.load_state else a.epochs) + 1):
        model.train()
        lr = C.schedule_lr(epoch, a.epochs)
        for g in opt.param_groups:
            g["lr"] = lr
        order = rng.permutation(len(tz))
        total, seen = 0.0, 0
        for s in range(0, len(order), pilot.FINE_BATCH):
            loc = order[s:s + pilot.FINE_BATCH]
            b = {k: torch.from_numpy(tstore[k][loc]).to(device) for k in KEYS}
            b["table_descriptor"] = descriptor
            b["image"] = C.d4(b["image"], torch.randint(8, (len(loc),), generator=gen, device=device))
            if a.ft_sigma_max > 0:
                b = deg(b, torch.rand(len(loc), generator=gen, device=device) * a.ft_sigma_max, gen)
            b = C.masked(b, euclid)
            if a.u_dropout > 0:
                keep_u = torch.ones_like(b["table_mask"])
                keep_u[:, U_SLOT] = torch.rand(len(loc), generator=gen, device=device) >= a.u_dropout
                had_u = b["table_mask"][:, U_SLOT] & b["table_available"]
                u_seen += had_u.sum()
                u_hidden += (had_u & ~keep_u[:, U_SLOT]).sum()
                b = C.masked(b, keep_u)
            opt.zero_grad(set_to_none=True)
            if a.bins:
                wl = wtt[loc].to(device)
                lg = torch.log_softmax(model(side("trainstore", loc), **{k: b[k] for k in C.IT_ARGS}).float(), 1)
                loss = (wl * -(tgt[loc].to(device) * lg).sum(1)).sum() / wl.sum()
                C.check(torch.isfinite(loss), "finite loss")
                loss.backward()
                torch.nn.utils.clip_grad_norm_(params, pilot.CLIP_NORM)
                opt.step()
                total += float(loss.detach()) * len(loc)
                seen += len(loc)
                continue
            m, sc = model(side("trainstore", loc), **{k: b[k] for k in C.IT_ARGS})
            pred = base_tr[loc].to(device) + m
            wl = wtt[loc].to(device)
            loss = (wl * ((pred - yt[loc].to(device)).abs() * torch.exp(-sc) + sc)).sum() / wl.sum()
            C.check(torch.isfinite(loss), "finite loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, pilot.CLIP_NORM)
            opt.step()
            total += float(loss.detach()) * len(loc)
            seen += len(loc)
        if epoch % 5 == 0 or epoch == a.epochs:
            if zval is not None:
                pv = predict("zval", ex(ext["zval"]), len(zval))
                history.append(dict(epoch=epoch, lr=lr, train_nll=total / seen, valid=C.metrics(zval, np.expm1(pv["base"] + pv["mu"]))))
            else:
                pv = predict("valid", pk(vi), len(vi))
                history.append(dict(epoch=epoch, lr=lr, train_nll=total / seen, valid=C.metrics(zv, np.expm1(pv["base"] + pv["mu"]))))
            pilot.log(phase="ft_v2", tag=a.tag, seed=a.seed, epoch=epoch, valid_nmad=round(history[-1]["valid"]["nmad"], 4),
                      valid_out=round(history[-1]["valid"]["outliers"], 4))
    if a.load_state:
        pv = predict("valid", pk(vi), len(vi))
        history = [dict(epoch=0, lr=0.0, train_nll=float("nan"), valid=C.metrics(zv, np.expm1(pv["base"] + pv["mu"])), loaded_state=a.load_state)]
    tr = predict("trainstore", ex(tstore), len(tz))
    s90, s99 = float(np.percentile(tr["s"], 90)), float(np.percentile(tr["s"], 99))
    torch.save(C.state_copy(model), out_dir / f"{name}_state.pt")
    proxy_info = {}
    if a.cdfs_split:
        sp = np.load(a.cdfs_split)
        with h5py.File(C.FULL / "h5_cdfs/cdfs.h5", "r") as h:
            cids = h["object_id"][:]
            trained = np.concatenate([packet.ids[np.r_[ti, vi]]] + extra_train_ids)
            sel = np.flatnonzero(np.isin(cids, sp["proxy_ids"]) & ~np.isin(cids, trained))
            cdat = {k: h[k][:][sel] for k in KEYS}
        cids = cids[sel]
        C.check(not np.isin(cids, sp["train_ids"]).any(), "proxy rows outside the train half")
        tr = {k: v.copy() for k, v in cdat.items()}
        hit = 0
        if a.proxy_table:
            d = np.load(a.proxy_table)
            pm = {int(o): j for j, o in enumerate(d["object_id"])}
            for r_, o in enumerate(cids):
                j = pm.get(int(o), -1)
                if j >= 0 and int(d["status"][j]) == 0:
                    tr["table_values"][r_], tr["table_mask"][r_], tr["table_available"][r_] = d["table_values"][j], d["table_mask"][j], d["table_available"][j]
                    hit += 1
        proxy_info = dict(split=a.cdfs_split, proxy_rows=int(len(cids)), dropped_trained=int(np.isin(sp["proxy_ids"], trained).sum()),
                          proxy_table=a.proxy_table, translated_rows=hit)
        pilot.log(phase="proxy", **proxy_info)
        for nm, dd in (("cdfsB_nat", cdat), ("cdfsB_tr", tr)):
            sides[nm] = dict(ids=cids, base=np.zeros(len(cids)), phz_ok=np.zeros(len(cids), bool))
            ext[nm] = dd
    preds = dict(valid=predict("valid", pk(vi), len(vi)), north=predict("north", pk(ni), len(ni)))
    for nm, data in ext.items():
        preds[nm] = predict(nm, ex(data), len(sides[nm]["ids"]))
    flat = {f"{k}_{c}": v[c] for k, v in preds.items() for c in ("base", "mu", "s")}
    flat.update({f"{k}_object_id": sides[k]["ids"] for k in preds})
    flat.update({f"{k}_phz_ok": sides[k]["phz_ok"] for k in preds})
    np.savez(out_dir / f"{name}_pred.npz", **flat)
    g = lambda s: np.clip((s99 - s) / (s99 - s90), 0, 1)  # noqa: E731
    pv = preds["valid"]
    gated = C.metrics(zv, np.expm1(pv["base"] + (g(pv["s"]) * pv["mu"] if a.head == "anchor" else pv["mu"])))
    (out_dir / f"{name}.json").write_text(json.dumps(dict(
        args=vars(a), tag_note=a.tag_note, deep_counts=deep_counts, proxy=proxy_info,
        u_dropout=dict(p=a.u_dropout, slot=U_SLOT, band=U_BAND, rows_with_u=int(u_seen), rows_hidden=int(u_hidden)),
        n_train=int(len(tz)), s90=s90, s99=s99, fvalid_ungated=history[-1]["valid"], fvalid_gated=gated, history=history,
        north_labels_read=False, phz_fill=fill,
        zval=None if zval is None else dict(ids=[int(o) for o in sides["zval"]["ids"]], z=[float(x) for x in zval]), state_sha256=C.sha(out_dir / f"{name}_state.pt"),
        source_sha256={str(p): C.sha(p) for p in (Path(__file__), Path(C.__file__))}, seconds=time.monotonic() - start), indent=1) + "\n")
    pilot.log(phase="ft_v2_done", tag=a.tag, seed=a.seed, fvalid=history[-1]["valid"], seconds=time.monotonic() - start)
    packet.close()


if __name__ == "__main__":
    sys.exit(main())
