"""Problems that real collection of demonstrations runs into, planted on purpose so that the checks can be graded."""
import numpy as np

from .teach import demonstrate, plan
from . import teach
from .world import SENSOR, STEPS

KINDS = ("late", "offset", "pause", "frozen", "failed")


def spoil(d, kind, r, world):
    see, done = d["seen"].copy(), d["done"].copy()
    if kind == "late":                                              # commands were stamped later than the pictures of the state
        n = int(r.integers(6, 16)); done = np.concatenate([np.repeat(done[:1], n, 0), done[:-n]])
    elif kind == "offset":                                          # an encoder lost its zero point
        j = int(r.choice([0, 1, 2, 4])) + 7 * int(r.integers(2)); see[:, j] += r.choice([-1, 1]) * r.uniform(.06, .15)
    elif kind == "pause":                                           # the operator stopped to think; the recording ends too early
        t, n = int(r.integers(40, 220)), int(r.integers(40, 90))
        see, done = (np.concatenate([x[:t], np.repeat(x[t:t + 1], n, 0), x[t:]])[:STEPS] for x in (see, done))
        see[t:t + n] += (r.normal(size=(n, see.shape[1])) * SENSOR)[:len(see) - t]
        done[t:t + n, [i for i in range(14) if i % 7 != 6]] += (r.normal(size=(n, 12)) * .002)[:len(done) - t]
    elif kind == "frozen":                                          # the tracker lost the cube and repeated its last position
        t, n = int(r.integers(135, 190)), int(r.integers(60, 150)); see[t:t + n, 14:] = see[t, 14:]
    elif kind == "failed":                                          # the hand missed, and the recording was kept
        real = teach.plan
        try:
            teach.plan = lambda box, q: plan(box + [0, r.choice([-1, 1]) * r.uniform(.045, .07), 0], q)
            bad = demonstrate(world, d["seed"])
        finally:
            teach.plan = real
        see, done = bad["seen"], bad["done"]
    return {"seen": see, "done": done, "seed": d["seed"], "planted": kind}
