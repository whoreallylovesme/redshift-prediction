"""Bounded HDF5 batches and provenance utilities; no redshift reference lookup."""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
import h5py
import numpy as np
import torch

IT_KEYS = ("image", "table_values", "table_mask", "image_available", "table_available")
S_KEYS = ("spectrum", "spectrum_mask", "spectrum_metadata", "spectrum_available")


def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def write_json(path, value):
    with Path(path).open("x") as f:
        json.dump(value, f, indent=2, allow_nan=False)
        f.write("\n")


def state_copy(model):
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}


def state_digest(state):
    h = hashlib.sha256()
    for k, v in sorted(state.items()):
        a = v.detach().cpu().contiguous().numpy()
        h.update(k.encode() + str(a.dtype).encode() + str(a.shape).encode() + a.tobytes())
    return h.hexdigest()


def select_rows(dataset, indices):
    """h5py needs ascending unique indices; restore the exact requested order."""
    indices = np.asarray(indices, dtype=np.int64)
    if indices.ndim != 1 or len(indices) != len(np.unique(indices)):
        raise ValueError("one unique physical row per batch")
    if np.any(indices < 0) or np.any(indices >= len(dataset)):
        raise IndexError("batch rows outside dataset")
    order = np.argsort(indices, kind="stable")
    inverse = np.argsort(order, kind="stable")
    return dataset[indices[order]][inverse]


class Packet:
    def __init__(self, path):
        self.path = Path(path)
        self.f = h5py.File(path, "r", rdcc_nbytes=16_000_000, rdcc_nslots=1009)
        self.ids = self.f["object_id"][:]
        self.fields = self.f["field_code"][:]
        self.roles = self.f["role_bitmask"][:]
        if len(self.ids) != len(np.unique(self.ids)):
            raise ValueError("packet IDs must be unique after physical-component handling")
        self.indices = {s: self.f[s + "_indices"][:] for s in ("train", "valid", "test", "ssl")}
        for s, bit in (("train", 2), ("valid", 4), ("test", 8), ("ssl", 1)):
            i = self.indices[s]
            if len(i) != len(np.unique(i)) or np.any(i < 0) or np.any(i >= len(self.ids)):
                raise ValueError("invalid split indices")
            if not np.all((self.roles[i] & bit) != 0):
                raise ValueError("split and role bits disagree")
        if not np.all(self.fields[self.indices["train"]] == 1) or not np.all(self.fields[self.indices["valid"]] == 1):
            raise ValueError("supervised train/valid must be F only")
        if not np.all(self.fields[self.indices["test"]] == 0):
            raise ValueError("north is exclusively test")
        if not np.isin(self.fields[self.indices["ssl"]], [1, 2]).all():
            raise ValueError("SSL contains a forbidden field")
        for a, b in (("train", "valid"), ("train", "test"), ("valid", "test"), ("ssl", "valid"), ("ssl", "test")):
            if np.intersect1d(self.indices[a], self.indices[b]).size:
                raise ValueError("forbidden split overlap")
        if set(k for k in self.f.keys() if k.endswith("_z")) != {"train_z", "valid_z"}:
            raise ValueError("only F training/validation labels belong in model packet")
        self.z = {s: self.f[s + "_z"][:] for s in ("train", "valid")}
        for s, z in self.z.items():
            if z.shape != (len(self.indices[s]),) or not np.isfinite(z).all() or not np.all(z >= 0):
                raise ValueError("invalid F labels")
        for s in ('train', 'valid'):
            rows = self.indices[s]
            usable = select_rows(self.f['table_available'], rows).astype(bool)
            observed = select_rows(self.f['table_mask'], rows).astype(bool).sum(axis=1)
            if not np.all(usable & (observed >= 2)):
                raise ValueError('every frozen F fitting/validation row needs at least two measured table bands')
        self.descriptor = self.f["table_descriptor"][:]
        if self.descriptor.shape != (14, 18) or not np.isfinite(self.descriptor).all():
            raise ValueError("physical filter descriptor schema")

    def batch(self, indices, device, *, spectra=False, image=True):
        keys = IT_KEYS if image else tuple(k for k in IT_KEYS if k not in ("image", "image_available"))
        if spectra:
            keys += S_KEYS
        result = {k: torch.as_tensor(select_rows(self.f[k], indices), device=device) for k in keys}
        result["table_descriptor"] = torch.as_tensor(self.descriptor, device=device)
        if spectra:
            result["field_code"] = torch.as_tensor(self.fields[np.asarray(indices)], device=device)
            result["object_id"] = torch.as_tensor(self.ids[np.asarray(indices)], device=device)
        return result

    def close(self):
        self.f.close()


def d4(image, codes):
    """Exact joint D4 on all flux/RMS/mask planes; no interpolation or colour jitter."""
    if image.ndim != 4 or image.shape[-1] != image.shape[-2] or codes.shape != (len(image),):
        raise ValueError("square image batch and one D4 code per object")
    if torch.any((codes < 0) | (codes > 7)):
        raise ValueError("D4 code outside 0..7")
    transformed = torch.empty_like(image)
    for code in range(8):
        selected = codes == code
        if not torch.any(selected):
            continue
        x = torch.rot90(image[selected], code % 4, dims=(-2, -1))
        transformed[selected] = x.flip(-1) if code >= 4 else x
    return transformed


def schedule_lr(epoch, epochs, base_lr=3e-4, warmup=5):
    if not 1 <= epoch <= epochs or epochs <= warmup:
        raise ValueError("schedule epoch outside frozen bounds")
    if epoch <= warmup:
        return base_lr * epoch / warmup
    return base_lr * .5 * (1 + np.cos(np.pi * (epoch - warmup) / (epochs - warmup)))
