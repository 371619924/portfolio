"""Checks each demonstration from its own numbers, without knowing what was planted. Some problems can be repaired, others cannot."""
import numpy as np

from .world import STEPS

ARM = [0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12]                       # joints without the grippers


def lag(d):
    """How many steps the joints follow the commands. Negative: the joints moved first, which cannot happen."""
    v, c = np.diff(smooth(d["seen"][:, ARM]), axis=0), np.diff(smooth(d["done"][:, ARM]), axis=0)
    use = v.std(0) > 1e-3
    v, c = (v[:, use] - v[:, use].mean(0)) / v[:, use].std(0), (c[:, use] - c[:, use].mean(0)) / (c[:, use].std(0) + 1e-9)
    n = len(v)
    score = {k: (v[max(k, 0):n + min(k, 0)] * c[max(-k, 0):n - max(k, 0)]).mean() for k in range(-25, 26)}
    return max(score, key=score.get)


def gap(d):
    """Typical difference between command and joint, for each joint, while the arm is nearly still."""
    e, still = d["done"] - d["seen"][:, :14], np.abs(np.gradient(smooth(d["seen"][:, ARM]), axis=0)).max(1) < 4e-3
    return np.median(e[still if still.sum() > 20 else slice(None)], axis=0)


def smooth(x, n=9):
    k = np.ones(n) / n
    return np.stack([np.convolve(np.pad(c, n // 2, mode="edge"), k, "valid") for c in x.T], 1)


def pauses(d, least=25):
    """Stretches in which neither the commands nor the arms go anywhere although the task is not over. Trembling is not movement."""
    a = smooth(d["done"]); still = np.ones(len(a), bool)
    for t in range(len(a)):
        w = a[max(0, t - 8):t + 9]
        still[t] = np.ptp(w, 0).max() < .008
    out, start = [], None
    for t, s in enumerate(np.append(still, False)):
        if s and start is None:
            start = t
        elif not s and start is not None:
            if t - start >= least and t < STEPS - 60:
                out.append((max(0, start - 6), t + 6))
            start = None
    return out


def cube_lost(d, least=25):
    """The cube is reported at exactly the same spot in the air, or while the closed right hand carries it away."""
    s = d["seen"]
    same = np.abs(np.diff(s[:, 14:], axis=0)).max(1) < 1e-7
    moves = np.abs(np.diff(smooth(s[:, 7:13]), axis=0)).max(1) > 1e-3
    held = s[1:, 13] < .75
    run = best = 0
    for x, m, h, t in zip(same, moves, held, range(len(same))):
        run = run + (m and h and t > 130) if x else 0
        best = max(best, run)
    return best >= least


def inspect(demos):
    """Problems of each demonstration. Usual values come from the middle of the whole set, so nothing is tuned to one robot."""
    lags, gaps = np.array([lag(d) for d in demos]), np.array([gap(d) for d in demos])
    usual, mid = np.median(lags), np.median(gaps, 0)
    spread = np.median(np.abs(gaps - mid), 0) * 1.4826 + 1e-3
    out = []
    for i, d in enumerate(demos):
        p = {}
        if (n := int(usual - lags[i])) >= 4:
            p["late"] = n
        if not p and not pauses(d):
            z = np.abs(gaps[i] - mid) / spread; j = int(z[ARM].argmax())
            if z[ARM[j]] > 6 and abs(gaps[i] - mid)[ARM[j]] > .04:
                p["offset"] = (ARM[j], float((gaps[i] - mid)[ARM[j]]))
        if x := pauses(d):
            p["pause"] = x
        if cube_lost(d):
            p["frozen"] = True
        if d["seen"][:, 16].max() < .15:
            p["failed"] = True
        out.append(p)
    return out


def drop(demos, found):
    return [d for d, p in zip(demos, found) if not p]


def repair(demos, found):
    """Puts right what can be put right. A lost cube or a missed grasp cannot be repaired, so those recordings go."""
    out = []
    for d, p in zip(demos, found):
        if "frozen" in p or "failed" in p:
            continue
        s, a = d["seen"].copy(), d["done"].copy()
        if n := p.get("late"):
            a = np.concatenate([a[n:], np.repeat(a[-1:], n, 0)])
        if "offset" in p:
            j, e = p["offset"]; s[:, j] += e
        for t0, t1 in reversed(p.get("pause", [])):
            s, a = (np.concatenate([x[:t0], x[t1:]]) for x in (s, a))
            s, a = (np.concatenate([x, np.repeat(x[-1:], STEPS - len(x), 0)]) for x in (s, a))
        out.append({"seen": s, "done": a, "seed": d["seed"]})
    return out
