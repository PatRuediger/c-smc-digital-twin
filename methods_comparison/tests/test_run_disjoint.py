import json
from collections import Counter
from pathlib import Path

from methods_comparison.run_disjoint_check.run_disjoint import (
    RUN_SPLITS, assert_run_disjoint, generation_run_id, resolve, to_stored,
)


def test_committed_split_is_run_disjoint_3_1_1():
    s = json.loads(RUN_SPLITS.read_text())
    assert {k: len(v) for k, v in s.items()} == {"train": 300, "val": 100, "test": 100, "test_full": 660}
    assert_run_disjoint(s)
    for name, runs_per_cfg in (("train", 3), ("val", 1), ("test", 1), ("test_full", 1)):
        runs = {generation_run_id(e) for e in s[name]}
        per_cfg = Counter(r.split("/")[0] for r in runs)
        assert len(per_cfg) == 20 and set(per_cfg.values()) == {runs_per_cfg}
    assert all(not Path(e["image_path"]).is_absolute() for k in s for e in s[k])


def test_stored_path_round_trip(tmp_path):
    root = tmp_path / "Exp_09"
    p = root / "Exp_09_Polarized_OBB_strips1000_speedneg005/imgs/x_aolp.png"
    stored = to_stored(p, root)
    assert stored == "Exp_09/Exp_09_Polarized_OBB_strips1000_speedneg005/imgs/x_aolp.png"
    assert resolve(stored, root) == p
