"""A scripted teacher that shows the task. It plans hand paths, turns them into joint targets and corrects them for friction, as a person at
the controls would. Speed, path height and grasp point differ from one demonstration to the next."""
import numpy as np

from .world import STEPS, World


def plan(box, r):
    """Keyframes of both hands: time, place of the fingertips, tilt, roll, gripper."""
    k = r.uniform(.85, 1.1)                                         # how fast this demonstration is
    grab = box + [0, r.uniform(-.005, .005), r.uniform(-.004, .004)]
    meet = np.array([r.uniform(-.01, .01), .5 + r.uniform(-.01, .01), .25 + r.uniform(-.01, .01)])
    up, d = r.uniform(.08, .12), 1.05
    right = [(0, None, -.1, 0, .1), (85, grab + [0, 0, up], d, 0, 1), (120, grab, d, 0, 1), (145, grab, d, 0, 0), (205, meet, d * .6, 0, 0), (275, meet, d * .6, 0, 0), (290, meet, d * .6, 0, 1), (330, meet + [.12, 0, 0], d * .6, 0, 1)]
    left = [(0, None, -.1, 0, .1), (120, meet + [-.13, 0, 0], 0, np.pi / 2, 1), (205, meet + [-.13, 0, 0], 0, np.pi / 2, 1), (245, meet + [-.012, 0, 0], 0, np.pi / 2, 1), (270, meet + [-.012, 0, 0], 0, np.pi / 2, 0), (300, meet + [-.012, 0, 0], 0, np.pi / 2, 0), (335, meet + [-.1, 0, 0], 0, np.pi / 2, 0)]
    return [[(t * k, *x) for t, *x in side] for side in (left, right)]


def at(keys, t):
    for a, b in zip(keys, keys[1:]):
        if t <= b[0]:
            f = np.clip((t - a[0]) / (b[0] - a[0]), 0, 1); f = f * f * (3 - 2 * f)
            return [x + f * (y - x) for x, y in zip(a[1:], b[1:])]
    return list(keys[-1][1:])


def demonstrate(world, seed, tremor=.002):
    """One demonstration: what was seen and what was commanded at each step, and how far the task got."""
    r, see = np.random.default_rng([seed, 1]), world.reset(seed)
    keys = plan(world.d.qpos[16:19] * [1, 1, 0] + [0, 0, .038], r)
    q = [world.d.qpos[a:a + 6].copy() for a in (0, 8)]
    for i, side in enumerate(("left", "right")):                    # the path begins where the hand is
        b = world.hand[side]
        keys[i][0] = (0, world.d.xpos[b] + world.d.xmat[b].reshape(3, 3) @ [.12, 0, 0], *keys[i][0][2:])
    extra, O, A = [np.zeros(6), np.zeros(6)], [], []
    for t in range(STEPS):
        a = []
        for i, side in enumerate(("left", "right")):
            pos, down, roll, grip = at(keys[i], t)
            q[i] = world.reach(side, pos, down, roll, q[i], 12)
            now = world.d.qpos[8 * i:8 * i + 6]
            extra[i] = np.clip(extra[i] + .15 * (q[i] - now), -.3, .3)      # pushes against joint friction until the arm is there
            a += [*(q[i] + extra[i] + r.normal(size=6) * tremor), grip]     # a hand is never perfectly still
        O.append(see); A.append(np.array(a, np.float32))
        see = world.step(a)
    return {"seen": np.array(O), "done": np.array(A), "stage": world.best, "seed": seed}


if __name__ == "__main__":
    import time
    w, t = World(), time.time()
    s = [demonstrate(w, i)["stage"] for i in range(40)]
    print(s, sum(x == 4 for x in s), "of 40,", round((time.time() - t) / 40, 2), "s each")
