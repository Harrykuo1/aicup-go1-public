"""The upload's K-head path (``kg_head cache`` + ``KHeadCached``) gives the scores the bench
member gives, and its file stands in for ``kg_lr``'s. Needs the Human SL assets (skipped
without them); runs on the CPU."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from aicup_go.katago.humannet import CKPT, KATAGO_PY
from aicup_go.submit.formats import Question

pytestmark = [pytest.mark.slow,
              pytest.mark.skipif(not (Path(KATAGO_PY).exists() and Path(CKPT).exists()),
                                 reason="KataGo Human SL assets not present")]


def head_file(path: Path, maxply: int) -> Path:
    from aicup_go.player.kg_head import FEAT, build_head

    torch.manual_seed(0)
    cfg = {"head": "move", "hidden": 16, "dim": 8, "refs": 10, "cap": 64, "maxply": maxply}
    net = build_head(cfg, torch.zeros(FEAT), torch.ones(FEAT))
    torch.save({"config": cfg, "state_dict": net.state_dict()}, path)
    return path


def test_cache_and_cached_member_match_the_bench_member(tmp_path, monkeypatch):
    from test_kg_lr import episode

    from aicup_go.bench.layout import candidates_file, player_test_file
    from aicup_go.player.kg_head import KHeadCached, KHeadMember, cache_main
    from aicup_go.player.kg_lr import KataGoPoolLR
    from aicup_go.submit.formats import write_candidates, write_questions

    monkeypatch.setenv("PYTHONHASHSEED", "0")
    inp = episode()
    for pool in ("pub", "priv"):
        write_candidates(tmp_path / candidates_file(pool), inp.candidates["pub"])
        write_questions(tmp_path / player_test_file(pool),
                        [Question(f"{pool}_q_0", q.sgfs, q.colors) for q in inp.questions["pub"]])
    ck = head_file(tmp_path / "head.pth", maxply=160)
    out = tmp_path / "kg" / "features.npz"
    args = ["--test-dir", str(tmp_path), "--processes", "1", "--device", "cpu",
            "--ckpt", f"h={ck}"]
    assert cache_main([*args, "--out", str(out)]) == 0
    assert cache_main([*args, "--out", str(tmp_path / "kg" / "again.npz")]) == 0
    assert (tmp_path / "kg" / "features.npz.digest").read_text() \
        == (tmp_path / "kg" / "again.npz.digest").read_text()
    bench = KHeadMember({"h": str(ck)}, processes=1, device="cpu").predict_all(inp)
    cached = KHeadCached(str(out), "h", str(ck)).predict(inp)
    np.testing.assert_allclose(cached["pub"][2], bench["h-lr"]["pub"][2], rtol=1e-9, atol=1e-9)
    assert cached["pub"][:2] == bench["h-lr"]["pub"][:2]
    # the same file feeds kg_lr's members (its 1,536 parts of ply < 160)
    kg = KataGoPoolLR(device="cpu", features=str(out)).predict(inp)
    np.testing.assert_allclose(kg["pub"][2], bench["kg-lr2"]["pub"][2], rtol=1e-9, atol=1e-9)
    other = head_file(tmp_path / "other.pth", maxply=160)
    torch.manual_seed(1)
    blob = torch.load(other, weights_only=False)
    blob["state_dict"]["mu"] = blob["state_dict"]["mu"] + 1
    torch.save(blob, other)
    with pytest.raises(ValueError, match="is not the head"):
        KHeadCached(str(out), "h", str(other))
    with pytest.raises(ValueError, match="no head"):
        KHeadCached(str(out), "g", str(ck))
