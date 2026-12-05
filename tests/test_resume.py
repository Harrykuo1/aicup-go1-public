"""Training that can stop and continue (aicup_go.common.resume)."""

from __future__ import annotations

import json

import pytest
import torch

from aicup_go.common.resume import Checkpoint, batch_indices, check_resume


def round_robin(start: int, steps: int, workers: int) -> list[int]:
    """The order a DataLoader takes batches from iterable workers: one from each in turn."""
    its = [iter(batch_indices(start, steps, w, workers)) for w in range(workers)]
    out, alive = [], list(range(workers))
    while alive:
        for w in list(alive):
            try:
                out.append(next(its[w]))
            except StopIteration:
                alive.remove(w)
    return out


@pytest.mark.parametrize("workers", [1, 3, 12])
@pytest.mark.parametrize("start", [0, 5, 37])
def test_stream_two_is_one_sequence_for_any_workers(start, workers):
    assert round_robin(start, 50, workers) == list(range(start, 50))


def test_checkpoint_round_trip_and_yield(tmp_path):
    ck = Checkpoint(tmp_path, every=10, max_minutes=0, yield_file=str(tmp_path / "YIELD"))
    assert ck.due(10, 100) and not ck.due(15, 100) and not ck.due(100, 100)
    assert ck.stop_requested() == ""
    net = torch.nn.Linear(3, 2)
    ck.save(step=10, model=net.state_dict(), history=[{"step": 10}])
    torch.manual_seed(123)
    expected = torch.rand(1)
    torch.manual_seed(0)
    saved = Checkpoint(tmp_path, 10, 0, "").load()  # restores the RNG state saved above
    assert saved["step"] == 10 and saved["history"] == [{"step": 10}]
    assert torch.equal(saved["model"]["weight"], net.weight)
    assert not torch.equal(torch.rand(1), expected)  # the RNG is the saved one, not seed 123
    (tmp_path / "YIELD").touch()
    assert "yield file" in ck.stop_requested()


def test_resume_needs_the_same_commit_and_arguments(tmp_path):
    (tmp_path / "run.json").write_text(json.dumps(
        {"args": {"steps": 100, "resume": "", "max_minutes": 0.0}, "git": {"commit": "abc"}}))
    (tmp_path / "resume.pt").touch()
    check_resume(tmp_path, {"steps": 100, "resume": str(tmp_path), "max_minutes": 60.0},
                 {"commit": "abc"})
    with pytest.raises(SystemExit, match="commit"):
        check_resume(tmp_path, {"steps": 100}, {"commit": "def"})
    with pytest.raises(SystemExit, match="steps"):
        check_resume(tmp_path, {"steps": 200}, {"commit": "abc"})
    (tmp_path / "final_model.pth").touch()
    with pytest.raises(SystemExit, match="finished"):
        check_resume(tmp_path, {"steps": 100}, {"commit": "abc"})


def test_resume_binds_clean_tree_machine_and_data(tmp_path):
    env = {"host": "gpu-host-1", "torch": "2.5", "gpus": ["NVIDIA GPU A, 550, 49140 MiB"]}
    (tmp_path / "run.json").write_text(json.dumps(
        {"args": {"steps": 100}, "git": {"commit": "abc", "dirty": False}, "env": env}))
    (tmp_path / "resume.pt").touch()
    check_resume(tmp_path, {"steps": 100}, {"commit": "abc", "dirty": False}, dict(env))
    with pytest.raises(SystemExit, match="clean"):
        check_resume(tmp_path, {"steps": 100}, {"commit": "abc", "dirty": True}, dict(env))
    with pytest.raises(SystemExit, match="host"):
        check_resume(tmp_path, {"steps": 100}, {"commit": "abc"}, {**env, "host": "gpu-host-2"})
    with pytest.raises(SystemExit, match="gpus"):
        check_resume(tmp_path, {"steps": 100}, {"commit": "abc"},
                     {**env, "gpus": ["NVIDIA GPU B, 550, 12288 MiB"]})
    (tmp_path / "resume.pt").unlink()
    ck = Checkpoint(tmp_path, 10, 0, "", {"train_mask_sha256": "m1", "players": "p1"})
    ck.save(step=10)
    assert Checkpoint(tmp_path, 10, 0, "", {"train_mask_sha256": "m1", "players": "p1"}
                      ).load()["step"] == 10
    with pytest.raises(SystemExit, match="players"):
        Checkpoint(tmp_path, 10, 0, "", {"train_mask_sha256": "m1", "players": "p2"}).load()


def test_loader_generator_keeps_the_global_rng():
    from aicup_go.common.resume import loader_generator

    assert loader_generator(0, 1) is None
    data = torch.utils.data.DataLoader(range(4), batch_size=None, num_workers=0,
                                       generator=loader_generator(0, 2))
    torch.manual_seed(5)
    before = torch.get_rng_state()
    iter(data)
    assert torch.equal(torch.get_rng_state(), before)
