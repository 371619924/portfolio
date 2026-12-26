"""Films two policies side by side: ACT trained on 60 good recordings, and on 60 of which half are faulty. Same cube position for both.
MUJOCO_GL=egl python3 -m lab.film OUT.mp4     (needs ffmpeg and a graphics driver; about five minutes)"""
import subprocess, sys
from concurrent.futures import ProcessPoolExecutor

import mujoco
import numpy as np
import torch

from .learn import REPLAN, evaluate, train
from .run import BASE, TEST, collect
from .world import STEPS, World

W, H, EVERY = 640, 480, 2                                           # 25 pictures a second


def learn(data):
    torch.set_num_threads(1)
    world = World(); net, scale, _ = train(collect({**BASE, "data": data}, world), "act")
    return net, scale, evaluate(net, scale, TEST, world)


@torch.no_grad()
def film(net, scale, seed):
    world = World(); eye = mujoco.Renderer(world.m, H, W); cam = mujoco.MjvCamera()
    cam.lookat[:], cam.distance, cam.azimuth, cam.elevation = (0, .5, .15), 1.35, 90, -28
    torch.manual_seed(seed); see, out = world.reset(seed), []
    for t in range(STEPS):
        if t % REPLAN == 0:
            plan = (net.act(((torch.tensor(see) - scale.om) / scale.os)[None])[0] * scale.as_ + scale.am).numpy()
        see = world.step(plan[t % REPLAN])
        if t % EVERY == 0:
            eye.update_scene(world.d, cam); out.append(eye.render().copy())
    return out, world.best


def main():
    with ProcessPoolExecutor(2) as pool:
        good, bad = pool.map(learn, ("clean", "raw"))
    print("good", np.mean([s == 4 for s in good[2]]), "half faulty", np.mean([s == 4 for s in bad[2]]))
    seeds = [s for s, a, b in zip(TEST, good[2], bad[2]) if a == 4 and b < 4][:3]
    p = subprocess.Popen(f"ffmpeg -y -loglevel error -f rawvideo -pix_fmt rgb24 -s {2 * W}x{H} -r 25 -i - -c:v libx264 -crf 24 -pix_fmt yuv420p -movflags +faststart".split() + [sys.argv[1]], stdin=subprocess.PIPE)
    for s in seeds:
        (a, x), (b, y) = film(*good[:2], s), film(*bad[:2], s)
        print("position", s, "stages", x, y)
        for l, r in zip(a, b):
            p.stdin.write(np.concatenate([l, r], 1).tobytes())
    p.stdin.close(); p.wait()


if __name__ == "__main__":
    main()
