import os

import json
from pathlib import Path
import lmdb
import numpy as np
import pandas as pd
import tqdm
from data.skmtea import DownsampledVolumeSample, VolumeDataset
from data.subsample import Gaussian3DMaskFunc


def export_skmtea_to_lmdb(dataset, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    env_kspace = lmdb.open(f"{out_dir}/kspace", map_size=300*1024**3, readahead=False)
    env_maps   = lmdb.open(f"{out_dir}/maps",   map_size=300*1024**3, readahead=False)
    env_masks  = lmdb.open(f"{out_dir}/masks",  map_size=300*1024**3, readahead=False)
    env_target = lmdb.open(f"{out_dir}/target", map_size=300*1024**3, readahead=False)
    env_shapes = lmdb.open(f"{out_dir}/shapes", map_size=10*1024**2, readahead=False)

    with (env_kspace.begin(write=True) as txn_k, env_maps.begin(write=True) as txn_m,
          env_masks.begin(write=True) as txn_mask, env_target.begin(write=True) as txn_t,
          env_shapes.begin(write=True) as txn_s):
        written, skipped = 0, 0
        for i in tqdm.trange(len(dataset)):
            try:
                sample = dataset[i]
                kspace, maps = sample.kspace.numpy(), sample.maps.numpy()
                target, mask = sample.target.numpy(), sample.mask.numpy()
                shapes = json.dumps({"kspace": list(kspace.shape), "maps": list(maps.shape),
                                     "target": list(target.shape), "mask": list(mask.shape)}).encode()
                txn_k.put(f"{i}".encode(), kspace.tobytes())
                txn_m.put(f"{i}".encode(), maps.tobytes())
                txn_mask.put(f"{i}".encode(), mask.tobytes())
                txn_t.put(f"{i}".encode(), target.tobytes())
                txn_s.put(f"{i}".encode(), shapes)
                written += 1
            except Exception as e:
                skipped += 1
                print(f"Skipping {i}: {e}")
        print(f"Done. Written: {written}, Skipped: {skipped}")

    for env in [env_kspace, env_maps, env_masks, env_target, env_shapes]:
        env.close()


if __name__ == "__main__":
    base = os.environ["KIRNO_RAW_ROOT"]
    out_base = os.environ["KIRNO_DATA_ROOT"]

    split_fpaths = {}
    for split in ("train", "val", "test"):
        df = pd.read_csv(f"data/splits/{split}.csv")
        split_fpaths[split] = [f"{base}/{sid}.h5" for sid in df["scan_id"].tolist()]

    print(", ".join(f"{k}: {len(v)} samples" for k, v in split_fpaths.items()))

    # (scale, accel, res_label, mask std x, mask std y)
    configs = [
        # Quarter res: 128x128x80
        ([0.25, 0.25, 0.5],  4,  "128x128x80", 64., 25.),
        # Half res: 256x256x160
        ([0.5,  0.5,  1.0],  4,  "256x256x160", 128., 50.),
    ]

    for scale, accel, res_label, std_x, std_y in configs:
        for split, fpaths in split_fpaths.items():
            label = f"skmtea_{split}_{res_label}_{accel}x_lmdb"
            out_path = Path(f"{out_base}/{label}")

            # Skip if already has data
            shapes_path = f"{out_path}/shapes"
            if os.path.exists(shapes_path):
                try:
                    env = lmdb.open(shapes_path, readonly=True, lock=False)
                    with env.begin() as txn:
                        n = txn.stat()["entries"]
                    env.close()
                    if n > 0:
                        print(f"\n=== SKIP {label} (already has {n} samples) ===")
                        continue
                except:
                    pass

            print(f"\n=== Generating {label} ({len(fpaths)} samples) ===")
            mask_func = Gaussian3DMaskFunc(accelerations=[accel], stds_x=[std_x], stds_y=[std_y])
            dataset = VolumeDataset(fpaths, scale=scale, mask_func=mask_func)
            export_skmtea_to_lmdb(dataset, out_path)

    print("\n=== All done! ===")
