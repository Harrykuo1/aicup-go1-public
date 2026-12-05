"""kg_head 的同段位抽人（same_level_draw）。"""

import numpy as np

from aicup_go.player.kg_head import same_level_draw


def test_one_level_when_enough():
    level = np.repeat(np.arange(4), 50)  # 4 個段位各 50 人
    train = list(range(200))
    for seed in range(20):
        got = same_level_draw(np.random.default_rng(seed), train, level, 32)
        assert len(got) == 32 and len(set(got)) == 32
        assert len({int(level[p]) for p in got}) == 1


def test_fills_from_nearest_levels():
    level = np.array([0] * 5 + [1] * 40 + [2] * 40)
    train = list(range(len(level)))
    rng = np.random.default_rng(0)
    for _ in range(50):
        got = same_level_draw(rng, train, level, 20)
        lv = [int(level[p]) for p in got]
        assert len(got) == 20 and len(set(got)) == 20
        if 0 in lv:  # 段位 0 只有 5 人：補最近的段位 1
            assert sorted(set(lv)) == [0, 1] and lv.count(0) == 5


def test_only_training_players_and_deterministic():
    level = np.repeat(np.arange(3), 30)
    train = list(range(0, 90, 2))  # 只有偶數號是訓練玩家
    a = same_level_draw(np.random.default_rng(7), train, level, 10)
    b = same_level_draw(np.random.default_rng(7), train, level, 10)
    assert a == b
    assert all(p % 2 == 0 for p in a)


def test_neighbor_groups():
    from aicup_go.player.kg_head import neighbor_draw

    n = 40
    # 每人的鄰居：同一個 10 人小群的其他人在前（群 0～9、10～19…），再接其他人
    nbr = np.array([[j for j in range(n) if j != i and j // 10 == i // 10]
                    + [j for j in range(n) if j // 10 != i // 10] for i in range(n)])
    rng = np.random.default_rng(3)
    for _ in range(30):
        got = neighbor_draw(rng, list(range(n)), nbr, 20, group=10)
        assert len(got) == 20 and len(set(got)) == 20
        first = got[:10]
        assert len({p // 10 for p in first}) == 1  # 第一組是同一個小群


def test_neighbor_only_training_and_deterministic():
    from aicup_go.player.kg_head import neighbor_draw

    nbr = np.tile(np.arange(30), (30, 1))
    train = list(range(0, 30, 3))
    a = neighbor_draw(np.random.default_rng(5), train, nbr, 6, group=3)
    b = neighbor_draw(np.random.default_rng(5), train, nbr, 6, group=3)
    assert a == b and all(p % 3 == 0 for p in a) and len(set(a)) == 6
