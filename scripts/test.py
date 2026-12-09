"""
KIR-NO test evaluation, shardable: k-space branch kept at its TRAINED stencil, image cascades
RE-DISCRETISED on each evaluation grid.

Build the whole KIRNO at the train shape and at the grid
shape, strict-load the SAME state_dict into both (weights are geometry-portable), point the grid net's .kno at the
train net's .kno. Scoring = utils/eval.py run_lmdb()/run_fullres(), sharding (volume i % size == rank).
Writes <out-dir>/rank-<rank>.json after EVERY grid (`python utils/eval.py --aggregate <out-dir>` merges them).
"""
import os, time, json, argparse, warnings

S = os.environ.get("KIRNO_DATA_ROOT", "")
warnings.simplefilter("ignore")

import torch  # noqa: E402

GRID_SHAPE = {"qr": [128, 128, 80], "hr": [256, 256, 160], "fr": [512, 512, 320]}


class NS:
    pass


def psi_of(mod):
    for m in mod.modules():
        if hasattr(m, "psi_local_d"):
            return [m.psi_local_d, m.psi_local_h, m.psi_local_w]
    return None


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ckpt", required=True)
    p.add_argument("--label", required=True)
    p.add_argument("--grids", required=True, help="comma list from qr,hr,fr")
    p.add_argument("--train-shape", type=int, nargs=3, required=True)
    p.add_argument("--train-cutoff", type=float, default=0.04)
    p.add_argument("--qr-cas-cutoff", type=float, default=None)
    p.add_argument("--hr-cas-cutoff", type=float, default=None, help="default: --train-cutoff")
    p.add_argument("--fr-cas-cutoff", type=float, default=0.04)
    p.add_argument("--ks", type=int, nargs=3, default=[5, 5, 5])
    p.add_argument("--cas", type=int, default=1)
    p.add_argument("--chans", type=int, default=18)
    p.add_argument("--pools", type=int, default=4)
    p.add_argument("--n-samples", type=int, default=0, help="0 = all")
    p.add_argument("--shard-rank", type=int, default=0)
    p.add_argument("--shard-size", type=int, default=1)
    p.add_argument("--volumes", default=None,
                   help="explicit global volume indices (comma or colon list); overrides shard selection. "
                        "One runner call per volume; the rank json is rewritten after every volume.")
    p.add_argument("--accel", type=int, default=4)
    p.add_argument("--mask-seed", type=int, default=1234)
    p.add_argument("--norm-constant", type=float, default=3e7)
    p.add_argument("--up-factor", type=int, default=2)
    p.add_argument("--metrics-device", default="cpu", choices=["cpu", "cuda"])
    p.add_argument("--device", default="cuda")
    p.add_argument("--out-dir", required=True)
    p.add_argument("--dry", action="store_true", help="build, load, swap and print geometry; no data")
    a = p.parse_args()

    grids = [g.strip() for g in a.grids.split(",") if g.strip()]
    if not grids or set(grids) - set(GRID_SHAPE):
        p.error(f"--grids must be a comma list from qr,hr,fr (got {a.grids!r})")
    # A qr-trained checkpoint evaluates qr at its trained geometry, so no qr cascade cutoff is needed.
    if "qr" in grids and GRID_SHAPE["qr"] != list(a.train_shape) and a.qr_cas_cutoff is None:
        p.error("--qr-cas-cutoff is required for qr (0.04 is an even window at 128x128x80)")

    vols = None
    if a.volumes:
        vols = [int(v) for v in a.volumes.replace(":", ",").split(",") if v.strip()]
        if not vols or len(set(vols)) != len(vols) or min(vols) < 0:
            p.error(f"--volumes must be distinct non-negative indices (got {a.volumes!r})")
        print(f"[split] explicit volumes {vols} (file name rank {a.shard_rank} of {a.shard_size} jobs)", flush=True)

    import utils.eval as ek
    ek.RAW_BASE = os.environ.get("KIRNO_RAW_ROOT", "")
    ek.LMDB_QR = os.environ.get("LMDB_QR") or os.path.join(S, "skmtea_test_128x128x80_4x_lmdb")
    ek.LMDB_HR = os.environ.get("LMDB_HR") or os.path.join(S, "skmtea_test_256x256x160_4x_lmdb")
    src = {"qr": ek.LMDB_QR, "hr": ek.LMDB_HR, "fr": ek.RAW_BASE}
    for g in grids:
        assert os.path.exists(src[g]), f"{g} data missing: {src[g]}"
        print(f"[split] {g} data -> {src[g]}", flush=True)
    print(f"[split] shard {a.shard_rank}/{a.shard_size} accel={a.accel} mask_seed={a.mask_seed}", flush=True)

    ea = NS()
    for k in ("n_samples", "shard_rank", "shard_size", "accel", "mask_seed", "norm_constant",
              "up_factor", "metrics_device", "label"):
        setattr(ea, k, getattr(a, k))

    ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    sd = ck.get("state_dict", ck)
    sd = {k[6:] if k.startswith("model.") else k: v for k, v in sd.items()}

    def make(shape, cutoff):
        x = NS(); x.model = "kno"; x.ks = a.ks; x.cutoff = cutoff; x.cas = a.cas
        x.chans = a.chans; x.pools = a.pools; x.basis = "piecewise_linear3d"; x.in_shape = list(shape)
        t0 = time.time()
        net = ek.build_model(x)                    # the pipeline's own constructor call
        net.load_state_dict(sd, strict=True)       # strict: a partial load must fail loudly
        print(f"[split] built in_shape={tuple(shape)} cutoff={cutoff}: kno psi={psi_of(net.kno)} "
              f"cascade psi={psi_of(net.cascades)} ({time.time()-t0:.0f}s)", flush=True)
        return net

    net_tr = make(a.train_shape, a.train_cutoff)

    geom, out = {}, {}

    def write():
        os.makedirs(a.out_dir, exist_ok=True)
        fp = os.path.join(a.out_dir, f"rank-{a.shard_rank}.json")
        with open(fp + ".tmp", "w") as f:
            json.dump({"label": a.label, "rank": a.shard_rank, "size": a.shard_size, "ckpt": a.ckpt,
                       "grids": out, "geometry": geom,
                       "route": ("k-space branch at the trained stencil; image cascades re-discretised per grid "
                                 "(hr = trained geometry)")}, f, indent=1)
        os.replace(fp + ".tmp", fp)
        print(f"[split] wrote {fp} (grids so far: {list(out)})", flush=True)

    dev = torch.device(a.device)
    for g in grids:
        if list(GRID_SHAPE[g]) == list(a.train_shape):
            # the training grid: re-discretising there is the identity, both branches keep the trained geometry
            net = net_tr
            geom[g] = {"kno_shape": a.train_shape, "kno_cutoff": a.train_cutoff,
                       "cas_shape": a.train_shape, "cas_cutoff": a.train_cutoff}
        else:
            cut = {"qr": a.qr_cas_cutoff, "hr": a.hr_cas_cutoff, "fr": a.fr_cas_cutoff}[g]
            if cut is None:
                cut = a.train_cutoff
            net = make(GRID_SHAPE[g], cut)
            net.kno = net_tr.kno                       # k-space branch keeps the TRAINED stencil
            geom[g] = {"kno_shape": a.train_shape, "kno_cutoff": a.train_cutoff,
                       "cas_shape": GRID_SHAPE[g], "cas_cutoff": cut}
        geom[g]["kno_psi"] = psi_of(net.kno)
        geom[g]["cascade_psi"] = psi_of(net.cascades)
        print(f"\n########## GRID {g}: {geom[g]} ##########", flush=True)
        if a.dry:
            continue
        net = net.to(dev).eval()
        if dev.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
        t0 = time.time()

        def run(e):
            if g == "qr":
                return ek.run_lmdb(net, dev, ek.LMDB_QR, "qr", e)
            if g == "hr":
                return ek.run_lmdb(net, dev, ek.LMDB_HR, "hr", e)
            return ek.run_fullres(net, dev, e)

        def stamp():
            geom[g]["wall_s"] = round(time.time() - t0)
            if dev.type == "cuda":
                geom[g]["peak_vram_gib"] = round(torch.cuda.max_memory_allocated() / 2**30, 1)
                geom[g]["gpu"] = torch.cuda.get_device_name(0)

        if vols is None:
            out[g] = run(ea)
            stamp()
            write()
        else:
            # Pipeline selection is `i % shard_size == shard_rank`; size 100000 with rank v selects exactly global
            # index v (idx in the rows stays global, so --aggregate dedups correctly across jobs).
            out[g] = []
            geom[g]["volumes"] = vols
            for v in vols:
                e = NS()
                e.__dict__.update(vars(ea))
                e.shard_size, e.shard_rank = 100000, v
                out[g].extend(run(e))
                stamp()
                write()
        net.to("cpu")
        if dev.type == "cuda":
            torch.cuda.empty_cache()
    print("[dry] OK" if a.dry else "\n### SPLIT EVAL DONE", flush=True)


if __name__ == "__main__":
    main()
