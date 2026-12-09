"""Check the packed archive and its fixed train/validation/test split."""

import argparse
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def verify(root):
    meta = json.loads((root / "metadata.json").read_text(encoding="utf-8"))
    with np.load(root / "trajectories.npz", allow_pickle=False) as archive:
        data = dict(archive)
    angles, routing, membership = (data[k] for k in
                                   ("angles_deg", "trajectory_routing", "split_by_routing"))
    offsets, targets, local, arrivals = (data[k] for k in
        ("trajectory_offsets", "target_offsets", "target_local_indices", "arrival_local_indices"))
    positions, pull, axis = (data[k] for k in ("positions_mm", "pull_mm", "tip_axis"))
    nr, nt, nf = meta["routing_count"], meta["trajectory_count"], meta["frame_count"]
    assert angles.shape == (nr, 10) and len(np.unique(angles, axis=0)) == nr
    assert routing.shape == (nt,) and np.all((0 <= routing) & (routing < nr))
    assert membership.shape == (nr,) and set(membership.tolist()) == {0, 1, 2}
    assert offsets.shape == targets.shape == (nt + 1,)
    assert offsets[0] == targets[0] == 0 and offsets[-1] == nf
    assert targets[-1] == len(local) == meta["target_count"]
    assert np.all(np.diff(offsets) > 0) and np.all(np.diff(targets) > 0)
    assert positions.shape == (nf, 11, 3) and pull.shape == (nf,) and axis.shape == (nf, 3)
    assert np.isfinite(positions).all() and np.isfinite(pull).all() and np.isfinite(axis).all()
    assert np.allclose(positions[:, 0], 0) and np.allclose(np.linalg.norm(axis, axis=1), 1)
    assert arrivals.shape == (nt, 2)
    for tid, (length, pair) in enumerate(zip(np.diff(offsets), arrivals, strict=True)):
        assert 0 < pair[0] < pair[1] < length
        expected = np.union1d(np.arange(0, length, int(data["target_stride"])), pair)
        assert np.array_equal(local[targets[tid]:targets[tid + 1]], expected)
        frame = offsets[tid] + pair
        assert np.allclose(pull[frame], 20) and np.all((pull[frame] - pull[frame - 1]) * [1, -1] > 0)
    for i, name in enumerate(("train", "validation", "test")):
        select = membership[routing] == i
        assert len(np.unique(routing[select])) == (membership == i).sum()
        assert meta["split_counts"][name] == {"routings": int((membership == i).sum()),
            "trajectories": int(select.sum()), "targets": int(np.diff(targets)[select].sum())}
    print(f"Verified {nr:,} unique routings, {nt:,} trajectories, {nf:,} frames and {len(local):,} targets.")
    print(json.dumps(meta["split_counts"], indent=2))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data-root", type=Path, default=HERE / "random_offset_100k")
    verify(cli.parse_args().data_root)
