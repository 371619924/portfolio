"""The ALOHA simulation task "transfer cube": the right arm picks up a cube and hands it to the left arm, in MuJoCo."""
import importlib.util
from pathlib import Path

import mujoco
import numpy as np

STEPS, SUB = 400, 10                                                # 8 seconds at 50 Hz
CLOSED, OPEN = 0.021, 0.057
START = np.array([0, -0.96, 1.16, 0, -0.3, 0, 0.0], np.float64)
MODEL = Path(importlib.util.find_spec("gym_aloha").submodule_search_locations[0]) / "assets" / "bimanual_viperx_transfer_cube.xml"
OBS, ACT = 14 + 3, 14                                               # joints and grippers of both arms, position of the cube

SENSOR = np.array([.003] * 6 + [.01] + [.003] * 6 + [.01] + [.0015] * 3)      # noise of angle sensors (rad), grippers and cube tracker (m)


class World:
    def __init__(self):
        self.m = mujoco.MjModel.from_xml_path(str(MODEL))
        self.d = mujoco.MjData(self.m)
        n = lambda kind, name: mujoco.mj_name2id(self.m, kind, name)
        G, B = mujoco.mjtObj.mjOBJ_GEOM, mujoco.mjtObj.mjOBJ_BODY
        self.box, self.box_body, self.table = n(G, "red_box"), n(B, "box"), n(G, "table")
        self.finger = {s: {n(G, f"vx300s_{s}/10_{f}_gripper_finger") for f in ("left", "right")} for s in ("left", "right")}
        self.hand = {s: n(B, f"vx300s_{s}/gripper_link") for s in ("left", "right")}

    def reset(self, seed):
        r = np.random.default_rng(seed)
        mujoco.mj_resetData(self.m, self.d)
        for a in (0, 8):
            self.d.qpos[a:a + 6], self.d.qpos[a + 6:a + 8] = START[:6], (CLOSED + .003, -CLOSED - .003)
        self.d.qpos[16:19], self.d.qpos[19:23] = (r.uniform(0, .2), r.uniform(.4, .6), .05), (1, 0, 0, 0)
        self.d.ctrl[:] = self.d.qpos[:16]
        mujoco.mj_forward(self.m, self.d)
        self.best, self.noise = 0, np.random.default_rng([seed, 2])
        return self.see()

    def see(self):
        q = self.d.qpos
        grip = lambda a: (q[a + 6] - CLOSED) / (OPEN - CLOSED)
        exact = np.concatenate([q[:6], [grip(0)], q[8:14], [grip(8)], q[16:19]])
        return (exact + self.noise.normal(size=OBS) * SENSOR).astype(np.float32)

    def step(self, a):
        """a: target angles of both arms, and grippers from 0 (closed) to 1 (open)."""
        a = np.asarray(a, np.float64)
        for i, arm in enumerate((0, 8)):
            g = CLOSED + np.clip(a[7 * i + 6], 0, 1) * (OPEN - CLOSED)
            self.d.ctrl[arm:arm + 6], self.d.ctrl[arm + 6:arm + 8] = a[7 * i:7 * i + 6], (g, -g)
        np.clip(self.d.ctrl, self.m.actuator_ctrlrange[:, 0], self.m.actuator_ctrlrange[:, 1], out=self.d.ctrl)
        for _ in range(SUB):
            mujoco.mj_step(self.m, self.d)
        self.best = max(self.best, self.stage())
        return self.see()

    def stage(self):
        """1 right hand touches, 2 lifted, 3 left hand touches it too, 4 only the left hand holds it. The same stages as the original task."""
        t = set()
        for c in range(self.d.ncon):
            g = self.d.contact[c].geom
            if self.box in g:
                t.add(int(g[0] if g[1] == self.box else g[1]))
        left, right, table = bool(t & self.finger["left"]), bool(t & self.finger["right"]), self.table in t
        return 4 if left and not table and not right else 3 if left and right and not table else 2 if right and not table else 1 if right else 0

    def reach(self, side, pos, down, roll, q, rounds=60):
        """Joint angles that bring the fingertips of one arm to a place: damped least squares on the arm's own Jacobian."""
        d = self._ghost = getattr(self, "_ghost", None) or mujoco.MjData(self.m)
        o, base = (0, np.array([-.469, .5])) if side == "left" else (8, np.array([.469, .5]))
        face = np.arctan2(pos[1] - base[1], pos[0] - base[0])       # the hand points away from its shoulder, which keeps the wrist straight
        ca, sa, cy, sy, cr, sr = np.cos(down), np.sin(down), np.cos(face), np.sin(face), np.cos(roll), np.sin(roll)
        want = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]]) @ np.array([[ca, 0, sa], [0, 1, 0], [-sa, 0, ca]]) @ np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
        q, b, jp, jr = q.copy(), self.hand[side], np.zeros((3, self.m.nv)), np.zeros((3, self.m.nv))
        for _ in range(rounds):
            d.qpos[:], d.qpos[o:o + 6] = self.d.qpos, q
            mujoco.mj_kinematics(self.m, d); mujoco.mj_comPos(self.m, d)
            R = d.xmat[b].reshape(3, 3)
            tip = d.xpos[b] + R @ [TIP, 0, 0]
            e = np.concatenate([pos - tip, .3 * .5 * sum(np.cross(R[:, i], want[:, i]) for i in range(3))])
            if np.linalg.norm(e) < 1e-4:
                break
            mujoco.mj_jac(self.m, d, jp, jr, tip, b)
            J = np.concatenate([jp[:, o:o + 6], .3 * jr[:, o:o + 6]])
            q = np.clip(q + J.T @ np.linalg.solve(J @ J.T + 1e-4 * np.eye(6), e), self.m.jnt_range[o:o + 6, 0], self.m.jnt_range[o:o + 6, 1])
        return q


TIP = 0.120                                                         # from the hand's frame to between the fingertips
