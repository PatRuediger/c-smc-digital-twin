import sqlite3
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from yolo.build_obb_dataset import build, plan_split  # noqa: E402

FRAMES = list(range(350, 2000, 50))  # 33 measurement frames, as in the paper's sweep
SEEDS = [7, 44, 70, 99, 152]


def test_no_config_seed_leak_and_val_seed_held_out():
    # 2 configs x 5 seeds each
    runs = {("cfgA", s) for s in range(5)} | {("cfgB", s) for s in range(5)}
    split = plan_split(sorted(runs), val_seeds=1, train_seeds=2, rng_seed=0)
    train, val = set(split["train"]), set(split["val"])
    assert train.isdisjoint(val)                     # no (config, seed) in both
    for cfg in ("cfgA", "cfgB"):
        assert len({s for (c, s) in val if c == cfg}) == 1    # one held-out val seed per config
        assert len({s for (c, s) in train if c == cfg}) == 2  # two train seeds per config


def _fake_run(root: Path, cfg: str, batch: str) -> None:
    imgs = root / cfg / "imgs"
    (imgs / "polarization_output" / "aolp").mkdir(parents=True)
    con = sqlite3.connect(root / cfg / "stripGen_results.db")
    con.execute("CREATE TABLE results (random_seed INTEGER, measurement_frame INTEGER, "
                "image_path_aolp TEXT, bbox_path TEXT)")
    for seed in SEEDS:
        for f in FRAMES:
            # batch id differs per Blender process, so stems are unique across run folders
            base = f"20250101_000000_{batch}_seed{seed}_frame{f:04d}"
            aolp = f"{cfg}/imgs/polarization_output/aolp/{base}_aolp.png"
            bbox = f"{cfg}/imgs/{base}.txt"
            (root / aolp).write_bytes(b"")
            (root / bbox).write_text("0 0.5 0.5 0.2 0.05 0.3\n")
            con.execute("INSERT INTO results VALUES (?,?,?,?)", (seed, f, aolp, bbox))
    con.commit()
    con.close()


def test_paper_counts_440_220(tmp_path):
    exp = tmp_path / "Exp_09"
    for i in range(20):
        _fake_run(exp, f"Exp_09_Polarized_OBB_strips{i:04d}_speedneg005", f"{i:08x}")
    m = build(exp, tmp_path / "out", frame_stride=3, train_seeds=2, val_seeds=1, link=True)
    assert m["counts"] == {"train": 440, "val": 220}   # 20 configs x {2, 1} seeds x 11 frames
    labels = sorted((tmp_path / "out" / "labels" / "val").glob("*.txt"))
    assert len(labels) == 220
    assert len(labels[0].read_text().split()) == 9    # Ultralytics OBB corner format
