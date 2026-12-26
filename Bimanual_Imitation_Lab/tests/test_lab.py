import numpy as np
import pytest
import torch

from lab import faults, quality
from lab.learn import Scale, batches, evaluate, interval, train
from lab.policies import KINDS, PIECE
from lab.teach import demonstrate
from lab.world import ACT, OBS, STEPS, World

torch.set_num_threads(1)


@pytest.fixture(scope="module")
def world():
    return World()


@pytest.fixture(scope="module")
def demos(world):
    return [demonstrate(world, 70_000 + i) for i in range(12)]


def test_the_teacher_hands_over_the_cube_every_time(demos):
    assert all(d["stage"] == 4 and d["seen"].shape == (STEPS, OBS) and d["done"].shape == (STEPS, ACT) for d in demos)


def test_the_same_seed_gives_the_same_demonstration(world, demos):
    again = demonstrate(world, 70_000)
    assert np.array_equal(again["seen"], demos[0]["seen"]) and np.array_equal(again["done"], demos[0]["done"]) and not np.array_equal(again["seen"], demos[1]["seen"])


def test_doing_nothing_does_not_count_as_success(world):
    world.reset(3); start = world.d.qpos[:14].copy()
    for _ in range(100):
        world.step(np.r_[start[:6], 0, start[:6], 0])
    assert world.best == 0


def test_reach_brings_the_fingertips_to_the_target(world):
    from lab.world import TIP
    world.reset(1)
    for side, a, p in (("right", 8, [.1, .45, .1]), ("left", 0, [-.05, .5, .25])):
        world.reach(side, np.array(p), .5, 0, world.d.qpos[a:a + 6], 300); g, b = world._ghost, world.hand[side]
        assert np.allclose(g.xpos[b] + g.xmat[b].reshape(3, 3) @ [TIP, 0, 0], p, atol=2e-3)


@pytest.mark.parametrize("kind", faults.KINDS)
def test_planted_problems_are_named(world, demos, kind):
    r = np.random.default_rng(4); bad = faults.spoil(demos[0], kind, r, world)
    found = quality.inspect([bad] + demos[1:])
    assert kind in found[0] and not any(found[1:])


def test_repair_restores_the_original_recording(world, demos):
    r = np.random.default_rng(8)
    for kind, field in (("late", "done"), ("offset", "seen")):
        bad = faults.spoil(demos[0], kind, r, world); all_ = [bad] + demos[1:]
        fixed = quality.repair(all_, quality.inspect(all_))[0]
        worse, better = (np.abs(x[field][:380] - demos[0][field][:380]).mean() for x in (bad, fixed))
        assert better < worse / 3, kind


def test_what_cannot_be_repaired_is_left_out(world, demos):
    r = np.random.default_rng(2); all_ = [faults.spoil(demos[0], "failed", r, world), faults.spoil(demos[1], "late", r, world)] + demos[2:]
    f = quality.inspect(all_)
    assert len(quality.drop(all_, f)) == 10 and len(quality.repair(all_, f)) == 11


def test_the_end_of_a_recording_is_marked_as_not_real(demos):
    see, act, T = batches(demos[:2], PIECE, Scale(demos[:2]))
    assert act.shape == (2, STEPS + PIECE, ACT) and T == STEPS and torch.equal(act[0, STEPS], act[0, STEPS - 1])


@pytest.mark.parametrize("kind", KINDS)
def test_each_policy_learns_repeats_and_answers_with_a_motion(demos, kind):
    a, scale, late = train(demos, kind, steps=60, seed=1); b, _, _ = train(demos, kind, steps=60, seed=1); _, _, early = train(demos, kind, steps=2, seed=1)
    assert late < early and all(torch.equal(x, y) for x, y in zip(a.state_dict().values(), b.state_dict().values()))
    with torch.no_grad():
        assert a.act(torch.zeros(3, OBS)).shape == (3, a.piece, ACT)


def test_an_untrained_policy_fails(world, demos):
    assert max(evaluate(KINDS["act"]().eval(), Scale(demos), range(3), world)) < 4


def test_interval():
    lo, hi = interval(95, 100); assert lo == .888 and hi == .978 and interval(0, 100)[0] == 0
