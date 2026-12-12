"""Pilot I/S/T CLIP on the downloaded base cohort. SSL on F/S only, evaluation on F only, no N rows read."""
import os

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "4"
import argparse
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "src"))
from model import CLIPModel, ITNetwork  # noqa: E402
from stream import Packet, d4, schedule_lr, sha, state_copy, state_digest  # noqa: E402

SSL_EPOCHS, FINE_EPOCHS = 30, 40
SSL_BATCH, FINE_BATCH, INFER_BATCH = 256, 128, 512
LR, WD, CLIP_NORM = 3e-4, 1e-4, 5.0
HOLDOUT_SEED, HOLDOUT_FRAC = 20261027, 0.10
K, ALPHA, GROUP, BOOT, BOOT_SEED = 20, 1.0, 512, 2000, 20261030
MAX_STEPS = None
KEYS = ("image", "image_available", "table_values", "table_mask", "table_available",
        "spectrum", "spectrum_mask", "spectrum_metadata", "spectrum_available")
IT_ARGS = ("image", "table_values", "table_mask", "table_descriptor", "image_available", "table_available")


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def reset_rng(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def log(**kw):
    print(json.dumps(kw), flush=True)


def metrics(zt, zp):
    d = (zp - zt) / (1 + zt)
    check(np.isfinite(d).all(), "finite predictions")
    b = float(np.median(d))
    return dict(n=int(len(d)), nmad=float(1.4826 * np.median(np.abs(d - b))), bias=b,
                outliers=float(np.mean(np.abs(d) >= 0.15)))


def paired(zpa, zpb, zt, owner):
    da, db = (zpa - zt) / (1 + zt), (zpb - zt) / (1 + zt)
    uniq, inv = np.unique(owner, return_inverse=True)
    members = [np.flatnonzero(inv == i) for i in range(len(uniq))]
    rng = np.random.default_rng(BOOT_SEED)

    def stats(ix):
        a, b = da[ix], db[ix]
        na = 1.4826 * np.median(np.abs(a - np.median(a)))
        nb = 1.4826 * np.median(np.abs(b - np.median(b)))
        return na - nb, np.mean(np.abs(a) >= .15) - np.mean(np.abs(b) >= .15)
    point = stats(np.arange(len(zt)))
    reps = np.array([stats(np.concatenate([members[i] for i in rng.integers(0, len(uniq), len(uniq))]))
                     for _ in range(BOOT)])
    lo, hi = np.percentile(reps, [2.5, 97.5], axis=0)
    return dict(owners=int(len(uniq)), d_nmad=float(point[0]), d_nmad_ci=[float(lo[0]), float(hi[0])],
                d_out=float(point[1]), d_out_ci=[float(lo[1]), float(hi[1])])


class Memory:
    def __init__(self, packet, rows):
        self.rows = np.sort(np.asarray(rows, np.int64))
        self.pos = np.full(len(packet.ids), -1, np.int64)
        self.pos[self.rows] = np.arange(len(self.rows))
        breaks = np.flatnonzero(np.diff(self.rows) != 1) + 1
        starts, ends = np.r_[0, breaks], np.r_[breaks, len(self.rows)]
        self.data = {}
        for k in KEYS:
            ds = packet.f[k]
            out = np.empty((len(self.rows),) + ds.shape[1:], ds.dtype)
            for s, e in zip(starts, ends):
                out[s:e] = ds[self.rows[s]:self.rows[e - 1] + 1]
            self.data[k] = out
        self.fields, self.ids = packet.fields, packet.ids
        self.descriptor = torch.as_tensor(packet.descriptor)

    def batch(self, rows, device, spectra=True):
        p = self.pos[rows]
        check((p >= 0).all(), "row outside loaded F/S memory")
        out = {k: torch.from_numpy(self.data[k][p]).to(device, non_blocking=True)
               for k in KEYS if spectra or not k.startswith("spectrum")}
        out["table_descriptor"] = self.descriptor.to(device)
        out["field_code"] = torch.as_tensor(self.fields[rows])
        out["object_id"] = torch.as_tensor(self.ids[rows])
        return out


def holdout_tiles(packet):
    ssl = packet.indices["ssl"]
    owner = packet.f["owner_tile"][:]
    rng = np.random.default_rng(HOLDOUT_SEED)
    held = []
    for fc in (1, 2):
        tiles = np.unique(owner[ssl][packet.fields[ssl] == fc])
        held += rng.choice(tiles, max(1, round(HOLDOUT_FRAC * len(tiles))), replace=False).tolist()
    mask = np.isin(owner[ssl], held)
    return ssl[~mask], ssl[mask], sorted(int(t) for t in held), owner


def pretrain(it, mem, rows, seed, device):
    reset_rng(seed + 1000)
    clip = CLIPModel(it).to(device)
    head = state_digest(it.photoz_head.state_dict())
    params = clip.ssl_parameters()
    opt = torch.optim.AdamW(params, lr=LR, weight_decay=WD)
    rng = np.random.default_rng(seed + 1000)
    aug = torch.Generator(device=device).manual_seed(seed + 2000)
    history = []
    for epoch in range(1, SSL_EPOCHS + 1):
        clip.train()
        lr = schedule_lr(epoch, SSL_EPOCHS)
        for g in opt.param_groups:
            g["lr"] = lr
        order = rng.permutation(rows)
        total, seen, pairs, t0 = 0.0, 0, {}, time.monotonic()
        for s in range(0, len(order) - SSL_BATCH + 1, SSL_BATCH):
            r = order[s:s + SSL_BATCH]
            b = mem.batch(r, device)
            b["image"] = d4(b["image"], torch.randint(8, (len(r),), generator=aug, device=device))
            opt.zero_grad(set_to_none=True)
            loss, counts = clip(b)
            check(torch.isfinite(loss), "finite CLIP loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, CLIP_NORM)
            opt.step()
            total += float(loss.detach()) * len(r)
            seen += len(r)
            for k, n in counts.items():
                pairs[k] = pairs.get(k, 0) + n
            if MAX_STEPS and seen >= MAX_STEPS * SSL_BATCH:
                break
        history.append(dict(epoch=epoch, lr=lr, loss=total / seen, examples=seen, pair_examples=pairs,
                            seconds=time.monotonic() - t0))
        log(phase="ssl", seed=seed, **history[-1])
    check(head == state_digest(it.photoz_head.state_dict()), "SSL left the photo-z head untouched")
    return clip, history


def embed(clip, mem, rows, device):
    clip.eval()
    emb, avail = {k: [] for k in "IST"}, {k: [] for k in "IST"}
    with torch.no_grad():
        for s in range(0, len(rows), INFER_BATCH):
            e, a = clip.embeddings(mem.batch(rows[s:s + INFER_BATCH], device))
            for k in "IST":
                emb[k].append(e[k].float().cpu())
                avail[k].append(a[k].cpu())
    return {k: torch.cat(v).numpy() for k, v in emb.items()}, {k: torch.cat(v).numpy() for k, v in avail.items()}


def retrieval(emb, avail):
    out = {}
    for a, b in (("I", "S"), ("I", "T"), ("S", "T")):
        idx = np.random.default_rng(HOLDOUT_SEED).permutation(np.flatnonzero(avail[a] & avail[b]))
        top1, top5, ranks = [], [], []
        for g in range(len(idx) // GROUP):
            sl = idx[g * GROUP:(g + 1) * GROUP]
            sim = emb[a][sl] @ emb[b][sl].T
            for m in (sim, sim.T):
                r = (m > np.diag(m)[:, None]).sum(1)
                top1.append(np.mean(r == 0))
                top5.append(np.mean(r < 5))
                ranks.extend(r.tolist())
        out[a + "-" + b] = dict(objects=int(len(idx)), groups=len(idx) // GROUP, candidates=GROUP,
                                top1=float(np.mean(top1)), top5=float(np.mean(top5)),
                                median_rank=float(np.median(ranks)) + 1, chance_top1=1 / GROUP,
                                chance_top5=5 / GROUP)
    return out


def features(it, mem, rows, device):
    it.eval()
    out = []
    with torch.no_grad():
        for s in range(0, len(rows), INFER_BATCH):
            b = mem.batch(rows[s:s + INFER_BATCH], device, spectra=False)
            enc = it.encode(**{k: b[k] for k in IT_ARGS})
            out.append(torch.cat((enc.image.features, enc.table.features), 1).float().cpu())
    return torch.cat(out).numpy().astype(np.float64)


def standardize(a, b):
    mu, sd = a.mean(0), a.std(0) + 1e-8
    return (a - mu) / sd, (b - mu) / sd


def knn(tx, ty, vx):
    a, b = standardize(tx, vx)
    out = np.empty(len(b))
    for s in range(0, len(b), 256):
        q = b[s:s + 256]
        d2 = (q ** 2).sum(1)[:, None] + (a ** 2).sum(1)[None, :] - 2 * q @ a.T
        out[s:s + 256] = np.median(ty[np.argpartition(d2, K, axis=1)[:, :K]], axis=1)
    return out


def ridge(tx, ty, vx):
    a, b = standardize(tx, vx)
    a1, b1 = np.c_[a, np.ones(len(a))], np.c_[b, np.ones(len(b))]
    reg = ALPHA * np.eye(a1.shape[1])
    reg[-1, -1] = 0
    w = np.linalg.solve(a1.T @ a1 + reg, a1.T @ np.log1p(ty))
    return np.expm1(b1 @ w)


def probes(it, mem, ti, vi, zt, zv, device):
    ft, fv = features(it, mem, ti, device), features(it, mem, vi, device)
    out, preds = {}, {}
    for name, sl in (("I", slice(0, 256)), ("T", slice(256, 512)), ("IT", slice(0, 512))):
        for kind, fn in (("knn20", knn), ("ridge", ridge)):
            p = fn(ft[:, sl], zt, fv[:, sl])
            out[f"{name}_{kind}"] = metrics(zv, p)
            preds[f"{name}_{kind}"] = p
    return out, preds


def predict(model, mem, rows, device):
    model.eval()
    out = []
    with torch.no_grad():
        for s in range(0, len(rows), INFER_BATCH):
            b = mem.batch(rows[s:s + INFER_BATCH], device, spectra=False)
            out.append(model(**{k: b[k] for k in IT_ARGS}).float().cpu())
    return np.expm1(torch.cat(out).numpy().astype(np.float64))


def fine_tune(model, mem, ti, vi, zt, zv, seed, device):
    reset_rng(seed + 3000)
    rng = np.random.default_rng(seed)
    aug = torch.Generator(device=device).manual_seed(seed + 4000)
    params = list(model.parameters())
    opt = torch.optim.AdamW(params, lr=LR, weight_decay=WD)
    yt = torch.as_tensor(np.log1p(zt).astype("f4"))
    history = []
    for epoch in range(1, FINE_EPOCHS + 1):
        model.train()
        lr = schedule_lr(epoch, FINE_EPOCHS)
        for g in opt.param_groups:
            g["lr"] = lr
        order = rng.permutation(len(ti))
        total, seen, t0 = 0.0, 0, time.monotonic()
        for s in range(0, len(order), FINE_BATCH):
            loc = order[s:s + FINE_BATCH]
            b = mem.batch(ti[loc], device, spectra=False)
            b["image"] = d4(b["image"], torch.randint(8, (len(loc),), generator=aug, device=device))
            opt.zero_grad(set_to_none=True)
            loss = ((model(**{k: b[k] for k in IT_ARGS}) - yt[loc].to(device)) ** 2).mean()
            check(torch.isfinite(loss), "finite fine-tune loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, CLIP_NORM)
            opt.step()
            total += float(loss.detach()) * len(loc)
            seen += len(loc)
            if MAX_STEPS and seen >= MAX_STEPS * FINE_BATCH:
                break
        pv = predict(model, mem, vi, device)
        history.append(dict(epoch=epoch, lr=lr, train_log_mse=total / seen, valid=metrics(zv, pv),
                            seconds=time.monotonic() - t0))
        log(phase="fine", seed=seed, **history[-1])
    return pv, history


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--packet", type=Path, required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    if a.smoke:
        global SSL_EPOCHS, FINE_EPOCHS, MAX_STEPS
        SSL_EPOCHS, FINE_EPOCHS, MAX_STEPS = 6, 6, 2
    check(not a.out.exists(), "exclusive output")
    check(torch.cuda.is_available() and torch.cuda.device_count() == 1, "one selected CUDA device")
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.cuda.set_per_process_memory_fraction(0.25)
    device = torch.device("cuda:0")
    start = time.monotonic()
    pins = {str(p): sha(p) for p in (HERE / "src/model.py", HERE / "src/stream.py", Path(__file__))}
    packet = Packet(a.packet)
    ti, vi, ni = packet.indices["train"], packet.indices["valid"], packet.indices["test"]
    check((len(ti), len(vi), len(ni), len(packet.indices["ssl"])) == (17809, 1101, 7253, 30000), "frozen counts")
    ssl_fit, ssl_held, held_tiles, owner = holdout_tiles(packet)
    used = np.unique(np.concatenate([packet.indices["ssl"], ti, vi]))
    check(np.isin(packet.fields[used], [1, 2]).all() and not np.intersect1d(used, ni).size, "no N rows")
    zt, zv = packet.z["train"].astype(np.float64), packet.z["valid"].astype(np.float64)
    mem = Memory(packet, used)
    log(phase="loaded", seconds=time.monotonic() - start, rows=int(len(used)), ssl_fit=int(len(ssl_fit)),
        ssl_held=int(len(ssl_held)), held_tiles=len(held_tiles))
    a.out.mkdir(parents=True)
    reset_rng(a.seed)
    initial = state_copy(ITNetwork())
    arms, preds = {}, {}
    for arm in ("clip", "random"):
        reset_rng(a.seed)
        it = ITNetwork()
        it.load_state_dict(initial)
        it.to(device)
        result = {}
        if arm == "clip":
            clip, result["ssl_history"] = pretrain(it, mem, ssl_fit, a.seed, device)
            torch.save(state_copy(clip), a.out / "clip_state.pt")
        else:
            reset_rng(a.seed + 1000)
            clip = CLIPModel(it).to(device)
        emb, avail = embed(clip, mem, ssl_held, device)
        result["retrieval_heldout"] = retrieval(emb, avail)
        log(phase="retrieval", arm=arm, seed=a.seed, **{k: v["top1"] for k, v in result["retrieval_heldout"].items()})
        result["probes"], probe_preds = probes(it, mem, ti, vi, zt, zv, device)
        log(phase="probes", arm=arm, seed=a.seed, **{k: v["nmad"] for k, v in result["probes"].items()})
        del clip
        pv, result["fine_history"] = fine_tune(it, mem, ti, vi, zt, zv, a.seed, device)
        result["fine_final"] = result["fine_history"][-1]["valid"]
        arms[arm] = result
        preds[arm] = dict(fine=pv, **probe_preds)
        del it
        torch.cuda.empty_cache()
    vowner = owner[vi]
    comparisons = {"fine": paired(preds["clip"]["fine"], preds["random"]["fine"], zv, vowner)}
    for k in arms["clip"]["probes"]:
        comparisons[k] = paired(preds["clip"][k], preds["random"][k], zv, vowner)
    np.savez(a.out / "valid_predictions.npz", object_id=packet.ids[vi], z=zv, owner=vowner,
             **{f"{arm}_{k}": v for arm, d in preds.items() for k, v in d.items()})
    result = dict(status="SMOKE_ONLY" if a.smoke else "COMPLETE_PILOT_CLIP_F_ONLY", seed=a.seed, arms=arms, clip_minus_random=comparisons,
                  counts=dict(ssl_fit=int(len(ssl_fit)), ssl_heldout=int(len(ssl_held)), ftrain=int(len(ti)),
                              fvalid=int(len(vi)), north_rows_read=0),
                  heldout_tiles=held_tiles,
                  recipe=dict(ssl_epochs=SSL_EPOCHS, fine_epochs=FINE_EPOCHS, ssl_batch=SSL_BATCH,
                              fine_batch=FINE_BATCH, lr=LR, weight_decay=WD, temperature=0.1,
                              fine_selection="none, final epoch", knn_k=K, ridge_alpha=ALPHA,
                              retrieval_candidates=GROUP, augmentation="exact D4"),
                  packet_sha256=sha(a.packet), source_sha256=pins,
                  device=torch.cuda.get_device_name(0), torch=torch.__version__,
                  max_reserved_bytes=torch.cuda.max_memory_reserved(), seconds=time.monotonic() - start)
    (a.out / "result.json").write_text(json.dumps(result, indent=1) + "\n")
    packet.close()
    log(phase="done", seconds=result["seconds"])


if __name__ == "__main__":
    sys.exit(main())
