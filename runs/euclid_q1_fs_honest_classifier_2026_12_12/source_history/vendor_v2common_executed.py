"""CLIP v2 shared pieces: frozen pilot/full code imported unchanged; new augmentations and a learnable-temperature CLIP."""
import json
import math
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

WR = Path("/home/kadyrov/mash/astro/experiments/euclid_q1_week_report_2026_10_27")
PILOT = WR / "clip_pilot_v1"
FULL = WR / "clip_full_v1"
E = Path("/home/kadyrov/mash/astro/experiments/euclid_q1_clip_v2_2026_11")
for p in (FULL, PILOT, PILOT / "src"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
import pilot  # noqa: E402
from model import CLIPModel, FEATURE_DIM, ITNetwork, photoz_head  # noqa: E402
from stream import Packet, d4, schedule_lr, sha, state_copy  # noqa: E402

NORM = json.loads((PILOT / "h5/normalizers.json").read_text())
EUCLID = np.zeros(14, bool)
EUCLID[:4] = True
IT_ARGS = pilot.IT_ARGS


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


class Degrader:
    """S/N degradation (Hayat+2021 style): flux' = flux + sigma*rms*N(0,1), rms' = rms*sqrt(1+sigma^2).
    Applied in physical units by inverting the frozen asinh/log1p transforms; only observed pixels/bands change."""

    def __init__(self, device):
        im, t = NORM["image"], NORM["table"]
        m, s = torch.tensor(im["mean"], device=device), torch.tensor(im["std"], device=device)
        self.scale = torch.tensor(im["scale_ujy"], device=device).view(1, 4, 1, 1)
        self.mf, self.sf = m[:4].view(1, 4, 1, 1), s[:4].view(1, 4, 1, 1)
        self.mr, self.sr = m[4:].view(1, 4, 1, 1), s[4:].view(1, 4, 1, 1)
        self.tm, self.ts = torch.tensor(t["mean"], device=device), torch.tensor(t["std"], device=device)

    @torch.no_grad()
    def __call__(self, b, sigma, gen, image=True, table=True):
        if image:
            x = b["image"]
            mask = x[:, 8:12] > .5
            flux = self.scale * torch.sinh(x[:, :4] * self.sf + self.mf)
            rms = self.scale * torch.expm1(x[:, 4:8] * self.sr + self.mr)
            k = sigma.view(-1, 1, 1, 1)
            flux2 = flux + torch.randn(flux.shape, generator=gen, device=x.device) * rms * k
            rms2 = rms * torch.sqrt(1 + k * k)
            f2 = (torch.asinh(flux2 / self.scale) - self.mf) / self.sf
            r2 = (torch.log1p(rms2 / self.scale) - self.mr) / self.sr
            out = x.clone()
            out[:, :4] = torch.where(mask, f2, x[:, :4])
            out[:, 4:8] = torch.where(mask, r2, x[:, 4:8])
            b["image"] = out
        if table:
            tv, tmask = b["table_values"], b["table_mask"]
            fl = torch.sinh(tv[..., 0] * self.ts[0] + self.tm[0])
            er = torch.expm1(tv[..., 1] * self.ts[1] + self.tm[1])
            k = sigma.view(-1, 1)
            fl2 = fl + torch.randn(fl.shape, generator=gen, device=tv.device) * er * k
            er2 = er * torch.sqrt(1 + k * k)
            v2 = torch.stack(((torch.asinh(fl2) - self.tm[0]) / self.ts[0], (torch.log1p(er2) - self.tm[1]) / self.ts[1]), -1)
            b["table_values"] = torch.where(tmask[..., None], v2, tv)
        return b


def masked(b, keep):
    """keep: bool (14,) or (B,14); availability needs >=2 kept measured bands (same rule as ft_bands.masked)."""
    m = b["table_mask"] & keep
    b["table_mask"] = m
    b["table_available"] = b["table_available"] & (m.sum(1) >= 2)
    return b


def band_dropout(b, gen, p_ground, p_euclid):
    euclid = torch.as_tensor(EUCLID, device=b["table_mask"].device)
    r = torch.rand(b["table_mask"].shape, generator=gen, device=b["table_mask"].device)
    keep = torch.where(euclid, r >= p_euclid, r >= p_ground)
    return masked(b, keep)


class CLIPV2(CLIPModel):
    """Same encoders/projectors as the pilot; learnable temperature; optional spectra."""

    def __init__(self, it_network=None, with_spectra=True, init_temperature=0.07):
        super().__init__(it_network)
        self.logit_scale = nn.Parameter(torch.tensor(math.log(1 / init_temperature)))
        self.with_spectra = with_spectra

    def ssl_parameters(self):
        mods = [self.it_network.image_encoder, self.it_network.table_encoder, self.projectors["I"], self.projectors["T"]]
        if self.with_spectra:
            mods += [self.spectrum_encoder, self.projectors["S"]]
        return [p for m in mods for p in m.parameters()] + [self.logit_scale]

    def forward(self, batch):
        if not self.with_spectra:
            batch["spectrum_available"] = torch.zeros_like(batch["spectrum_available"])
        emb, av = self.embeddings(batch)
        if not self.with_spectra:
            emb.pop("S")
            av.pop("S")
        scale = self.logit_scale.clamp(max=math.log(100.)).exp()
        losses, counts = [], {}
        for a, c in combinations(sorted(emb), 2):
            ov = av[a] & av[c]
            n = int(ov.sum())
            counts[f"{a}__{c}"] = n
            if n < 2:
                continue
            za, zc = F.normalize(emb[a][ov], dim=1), F.normalize(emb[c][ov], dim=1)
            logits = za @ zc.T * scale
            tg = torch.arange(n, device=logits.device)
            losses.append((F.cross_entropy(logits, tg) + F.cross_entropy(logits.T, tg)) / 2)
        check(losses, "no contrastive pair")
        return torch.stack(losses).mean(), counts


def load_it_from_clip(path, kind):
    """kind 'v1': CLIPModel state (clip_full_v1); 'v2': CLIPV2 state. Returns the ITNetwork (encoders + untouched head)."""
    state = torch.load(path, map_location="cpu")
    clip = CLIPV2(ITNetwork()) if kind == "v2" else CLIPModel(ITNetwork())
    missing, unexpected = clip.load_state_dict(state, strict=True), None
    return clip.it_network


def metrics(zt, zp):
    return pilot.metrics(np.asarray(zt, np.float64), np.asarray(zp, np.float64))
