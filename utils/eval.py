"""Evaluation helpers called by scripts/test.py: data loading, model forward and metrics on the
quarter (qr), half (hr) and full (fr) resolution test grids.

The grids
---------
    qr   128x128x80    LMDB   (LMDB_QR)
    hr   256x256x160   LMDB   (LMDB_HR)
    fr   512x512x320   RAW    test .h5 files, via FullResSRDataset

``fr`` is not a stored dataset; it is built on the fly from the raw h5:

  1. ``VolumeDataset(scale=1.0, echo=1)`` reads the raw h5 at its NATIVE 512x512x160.
  2. Z is then 2x linearly upsampled to 320, giving 512x512x**320**.  ``maps`` and
     ``target`` are interpolated directly; ``kspace`` goes through adjoint-SENSE ->
     interpolate image -> forward-SENSE with the upsampled maps, and is then undersampled
     once with a mask generated at 512x512x320.
  3. kspace and target are divided by NORM_CONSTANT (3e7).

Each volume is evaluated inside its own try/except: an OOM records the volume as skipped
and the run continues.  The summary always reports how many volumes actually scored.
"""

import argparse
import json
import os
import time

import numpy as np
import torch
import pandas as pd
import torch.nn.functional as F  # noqa: E402
import meddlr.metrics.functional as metrics  # noqa: E402

from models.kirno import NOkVarnet3D  # noqa: E402
from engines.data_module import LMDBDataModule  # noqa: E402
from configs.datasets import LMDBVolumeValDatasetConfig  # noqa: E402
from data.skmtea import VolumeDataset, SenseModel  # noqa: E402
from data.subsample import Gaussian3DMaskFunc  # noqa: E402

# Set by scripts/test.py.
RAW_BASE = None
LMDB_QR = None
LMDB_HR = None


def build_model(a):
    # kernel_shape counts DISCO basis rings and angular sectors, not a convolution width, so a
    # non-cubic value like (3,4,4) is legitimate and must survive the checkpoint's config.
    ks = tuple(a.ks) if len(a.ks) == 3 else (a.ks[0],) * 3
    if a.model == "kno":
        return NOkVarnet3D(num_cascades=a.cas, chans=a.chans, pools=a.pools,
                           radius_cutoff=a.cutoff, kernel_shape=ks,
                           basis_type=a.basis, in_shape=tuple(a.in_shape))
    raise ValueError(a.model)


def _interp_last_axis(x, new_z):
    """Linear interpolation along the trailing axis, complex-aware."""
    shape = x.shape
    x_ = x.reshape(-1, shape[-1]).unsqueeze(1)
    if torch.is_complex(x_):
        r = F.interpolate(x_.real, size=new_z, mode="linear", align_corners=True)
        i = F.interpolate(x_.imag, size=new_z, mode="linear", align_corners=True)
        x_up = torch.complex(r, i)
    else:
        x_up = F.interpolate(x_, size=new_z, mode="linear", align_corners=True)
    new_shape = list(shape)
    new_shape[-1] = new_z
    return x_up.squeeze(1).reshape(*new_shape)


class FullResSRDataset(torch.utils.data.Dataset):
    """Native 512x512x160 from raw h5, then 2x linear upsample of z -> 512x512x320."""

    def __init__(self, fpaths, mask_func, echo=1, mask_seed=999, norm_constant=3e7,
                 up_factor=2):
        self.ds = VolumeDataset(fpaths, scale=1.0, echo=echo, mask_func=None,
                                mask_seed=mask_seed)
        self.mask_func = mask_func
        self.mask_seed = mask_seed
        self.norm = norm_constant
        self.up = up_factor
        self._reported = False

    def _make_mask(self, shape, new_z):
        """Build the sampling mask at the FULL-RES grid (stds scale with the axis)."""
        accel = int(self.mask_func.accelerations[0])
        mf = Gaussian3DMaskFunc(accelerations=[accel],
                                stds_x=[shape[1] // 4], stds_y=[new_z // 4])
        mask, _ = mf(tuple(shape), None, self.mask_seed)
        mask = torch.view_as_complex(mask)
        return mask

    def __len__(self):
        return len(self.ds)

    def __getitem__(self, idx):
        return self._getitem_mask_after(idx)

    def _getitem_mask_after(self, idx):
        """Upsample the FULL k-space, then undersample ONCE at 512x512x320."""
        s = self.ds[idx]                       # mask_func=None -> kspace is UNMASKED
        kspace, maps, target = s.kspace, s.maps, s.target
        new_z = kspace.shape[-1] * self.up

        maps_up = _interp_last_axis(maps, new_z)
        target_up = _interp_last_axis(target, new_z)

        img = SenseModel(maps.unsqueeze(0)).backward(kspace.unsqueeze(0))[0, 0]
        img_up = _interp_last_axis(img, new_z)
        k_full_up = SenseModel(maps_up.unsqueeze(0)).forward(
            img_up.unsqueeze(0).unsqueeze(0))[0]

        mask_up = self._make_mask(k_full_up.shape, new_z)
        kspace_up = k_full_up * mask_up
        if not self._reported:
            print(f"[fr] undersampled at the target grid; "
                  f"kspace nonzero fraction "
                  f"{float((kspace_up != 0).float().mean()):.5f}", flush=True)
            self._reported = True

        assert kspace_up.shape[-1] == new_z == maps_up.shape[-1] == target_up.shape[-1]
        return (kspace_up / self.norm, maps_up, target_up / self.norm, mask_up)


def _require_volume(pred, target):
    """Both tensors must be (B, C, X, Y, Z).

    meddlr selects its SSIM kernel from ``ndim``, and PSNR reduces over (batch, channel), so a
    4-D tensor is not a degraded 3-D metric -- it is a per-slice 2-D one, silently. Measured on
    one volume: SSIM 0.744 instead of 0.913, PSNR 23.29 instead of 31.25 dB.
    """
    if pred.ndim != 5 or target.ndim != 5:
        raise ValueError(
            f"3D metrics require (B,C,X,Y,Z); got pred {tuple(pred.shape)}, "
            f"target {tuple(target.shape)}"
        )


def score(pred, tgt, device="cpu"):
    """PSNR, SSIM and NMSE on magnitude volumes.

    ``device`` only moves where the arithmetic happens -- the formulas and dtype are
    unchanged, so cpu and cuda agree to float32 rounding.
    """
    pm = pred.abs().float().to(device)
    tm = tgt.abs().float().to(device)
    _require_volume(pm, tm)
    return dict(
        psnr=metrics.psnr(pm, tm).mean().item(),
        ssim_wang=metrics.ssim(pm, tm, method="wang").mean().item(),
        nmse=(((pm - tm) ** 2).sum() / (tm ** 2).sum()).item(),
    )


def summarise(tag, rows, n_total, label, shard=None):
    """Print one rank's partial result. Never a quotable table row -- see `aggregate`."""
    if not rows:
        print(f"### {label} @ {tag}: NO volumes scored (all skipped)", flush=True)
        return
    keys = ("psnr", "ssim_wang", "nmse")
    m = {k: float(np.mean([r[k] for r in rows])) for k in keys}
    s = {k: float(np.std([r[k] for r in rows], ddof=1)) if len(rows) > 1 else 0.0 for k in keys}
    where = f" rank {shard[0]}/{shard[1]}" if shard and shard[1] > 1 else ""
    print(f"PARTIAL{where} {label} @ {tag:2s} & PSNR {m['psnr']:.2f} +- {s['psnr']:.2f}"
          f" & SSIM_wang {m['ssim_wang']:.4f} +- {s['ssim_wang']:.4f}"
          f" & NMSE {m['nmse']:.4f} +- {s['nmse']:.4f}"
          f"  %% n={len(rows)}/{n_total} -- NOT a final row, run --aggregate", flush=True)


def aggregate(dirpath, label):
    """Merge the per-rank json files written by a sharded run and print the table.

    Volume indices are carried through so coverage is provable rather than assumed: if
    two ranks somehow scored the same volume, or a rank died and its volumes are simply
    absent, that shows up in the printed index count instead of silently changing the
    mean.
    """
    import glob

    files = sorted(glob.glob(os.path.join(dirpath, "rank-*.json")))
    if not files:
        raise SystemExit(f"no rank-*.json under {dirpath}")
    merged, ranks = {}, []
    for fp in files:
        with open(fp) as f:
            d = json.load(f)
        ranks.append(d.get("rank"))
        for g, rows in d.get("grids", {}).items():
            merged.setdefault(g, []).extend(rows)
    print(f"### merged {len(files)} rank files (ranks {sorted(r for r in ranks if r is not None)})",
          flush=True)
    for g in ("qr", "hr", "fr"):
        rows = merged.get(g)
        if not rows:
            continue
        # Deduplicate by volume index before averaging. Two rank files can carry the same
        # volume (a resubmitted shard, or overlapping --shard settings); averaging it twice
        # silently weights that volume double.
        rows = sorted(rows, key=lambda r: r.get("idx", -1))
        seen, unique = set(), []
        for r in rows:
            key = r.get("idx")
            if key is not None and key in seen:
                continue
            if key is not None:
                seen.add(key)
            unique.append(r)
        dup = len(rows) - len(unique)
        rows = unique
        idxs = [r.get("idx") for r in rows if r.get("idx") is not None]
        keys = ("psnr", "ssim_wang", "nmse")
        m = {k: float(np.mean([r[k] for r in rows])) for k in keys}
        s = {k: float(np.std([r[k] for r in rows], ddof=1)) if len(rows) > 1 else 0.0
             for k in keys}
        warn = f"  <-- dropped {dup} duplicate volume(s)" if dup else ""
        print(f"FINAL {label} @ {g:2s} & PSNR {m['psnr']:.2f} +- {s['psnr']:.2f}"
              f" & SSIM_wang {m['ssim_wang']:.4f} +- {s['ssim_wang']:.4f}"
              f" & NMSE {m['nmse']:.4f} +- {s['nmse']:.4f}"
              f"  %% n={len(rows)}, distinct_vols={len(set(idxs))}{warn}", flush=True)
    print("### AGGREGATE DONE", flush=True)


def run_lmdb(net, dev, root, tag, a):
    dm = LMDBDataModule(None, LMDBVolumeValDatasetConfig(root_dir=root,
                                                         norm_constant=a.norm_constant))
    dm.setup(stage="validate")
    rows, n = [], 0
    for i, b in enumerate(dm.val_dataloader()):
        if 0 < a.n_samples <= i:
            break
        if i % a.shard_size != a.shard_rank:
            continue
        n += 1
        try:
            with torch.inference_mode():
                p = net(b.kspace.to(dev), b.maps.to(dev), b.mask.to(dev))
            t = b.target.to(dev)
            while p.ndim > t.ndim:
                p = p.squeeze(1)
            while p.ndim < t.ndim:
                p = p.unsqueeze(1)
            r = score(p, t, a.metrics_device)
            r["idx"] = i
            rows.append(r)
            print(f"# {tag} vol{i}: psnr={r['psnr']:.2f} ssimW={r['ssim_wang']:.4f} "
                  f"nmse={r['nmse']:.4f}", flush=True)
            del p, t
        except torch.cuda.OutOfMemoryError as e:
            print(f"# {tag} vol{i}: SKIPPED (OOM) {str(e)[:70]}", flush=True)
        torch.cuda.empty_cache()
    summarise(tag, rows, n, a.label, (a.shard_rank, a.shard_size))
    return rows


def run_fullres(net, dev, a):
    df = pd.read_csv(os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "splits", "test.csv"))
    fpaths = [f"{RAW_BASE}/{fn}" for fn in df["file_name"] if os.path.exists(f"{RAW_BASE}/{fn}")]
    print(f"[fr] {len(fpaths)} raw test scans", flush=True)

    mask_func = Gaussian3DMaskFunc(accelerations=[a.accel],
                                   stds_x=[512 // 4], stds_y=[160 // 4])
    ds = FullResSRDataset(fpaths, mask_func, echo=1, mask_seed=a.mask_seed,
                          norm_constant=a.norm_constant, up_factor=a.up_factor)
    rows, n = [], 0
    for i in range(len(ds)):
        if 0 < a.n_samples <= i:
            break
        # Shard BEFORE ds[i]: at full res that skips a multi-GB h5 read and the whole
        # SENSE round-trip for volumes this rank does not own, which is where the
        # 4-way speedup actually comes from.
        if i % a.shard_size != a.shard_rank:
            continue
        n += 1
        t0 = time.time()
        try:
            k, mp, tg, mk = ds[i]
            with torch.inference_mode():
                p = net(k.unsqueeze(0).to(dev), mp.unsqueeze(0).to(dev), mk.unsqueeze(0).to(dev))
            t = tg.unsqueeze(0).to(dev)
            while p.ndim > t.ndim:
                p = p.squeeze(1)
            while p.ndim < t.ndim:
                p = p.unsqueeze(1)
            r = score(p, t, a.metrics_device)
            r["idx"] = i
            rows.append(r)
            print(f"# fr vol{i} ({os.path.basename(fpaths[i])}, C={k.shape[0]}): "
                  f"psnr={r['psnr']:.2f} ssimW={r['ssim_wang']:.4f} nmse={r['nmse']:.4f} "
                  f"[{time.time()-t0:.0f}s]", flush=True)
            del k, mp, tg, mk, p, t
        except torch.cuda.OutOfMemoryError as e:
            print(f"# fr vol{i} ({os.path.basename(fpaths[i])}): SKIPPED (OOM) "
                  f"{str(e)[:70]}", flush=True)
        except Exception as e:  # a bad scan must not kill 32 good ones
            print(f"# fr vol{i}: SKIPPED ({type(e).__name__}) {str(e)[:90]}", flush=True)
        torch.cuda.empty_cache()
    summarise("fr", rows, n, a.label, (a.shard_rank, a.shard_size))
    return rows


def main():
    p = argparse.ArgumentParser(description="Merge the rank-*.json files written by scripts/test.py "
                                            "and print the final table.")
    p.add_argument("--label", default="KIR-NO")
    p.add_argument("--aggregate", required=True,
                   help="merge every rank-*.json in this dir and print the final table")
    a = p.parse_args()
    aggregate(a.aggregate, a.label)


if __name__ == "__main__":
    main()
