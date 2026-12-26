# Bimanual Imitation Lab

Two simulated ALOHA arms learn to pass a cube from the right hand to the left by imitating demonstrations.
The lab compares three learning methods, measures how success grows with the number of demonstrations,
and shows what faulty recordings do to a policy and how much a data check wins back.

![results](results/results.png)

## Setup

```
pip install -r requirements.txt
pip install --no-deps gym-aloha==0.1.5
python3 -m pytest -q       # 17 tests, about 20 seconds
python3 -m lab.run         # skips every run already in results/runs.jsonl
python3 -m lab.report      # summary.json, results.png, and the grades of the data check
```

To repeat everything, delete `results/runs.jsonl` first. The 48 runs take about an hour and a half on two CPU cores.

## How it works

| File | Job |
|---|---|
| `lab/world.py` | The task in MuJoCo: 50 commands a second, 8 seconds, noisy sensors, five stages of progress |
| `lab/teach.py` | A scripted teacher that plans hand positions and solves the joint angles (inverse kinematics) |
| `lab/policies.py` | The three networks |
| `lab/learn.py` | Training, and evaluation on cube positions not used in training |
| `lab/faults.py` | Plants five kinds of recording problems |
| `lab/quality.py` | Finds, names, repairs or drops faulty recordings |
| `lab/run.py` | One line of settings is one experiment; every result is appended to a log |
| `lab/film.py` | Films two policies side by side (needs ffmpeg and a graphics driver) |

**Methods.** *One step at a time*: a plain network predicts the next command. *ACT*: a transformer predicts the next
40 commands at once, with a variational encoder during training. *Diffusion policy*: a transformer turns noise into
40 commands in several steps. Both replan every 10 commands. All are small (140,000 to 506,000 parameters).

## Results

Each number is 300 attempts: three training seeds, 100 new cube positions each. Brackets are 95% Wilson intervals over
the attempts. They do not cover the difference between seeds, so the seeds are listed too.

| Demonstrations | One step at a time | ACT | Diffusion policy |
|---|---|---|---|
| 10 | 35% [30, 41] | 72% [67, 77] | 70% [64, 75] |
| 30 | 79% [74, 83] | 94% [90, 96] | 84% [79, 88] |
| 100 | 93% [90, 96] | 99% [98, 100] | 87% [83, 90] |

With 10 demonstrations ACT's three seeds gave 58%, 72% and 87%: one training run says little.

| ACT, 60 recordings | Success | Each seed |
|---|---|---|
| All good | 99% [98, 100] | 100, 98, 100 |
| Half faulty, used as is | 78% [73, 82] | 71, 69, 93 |
| Faulty ones left out (30 remain) | 98% [96, 99] | 94, 100, 100 |
| Repaired where possible (48 remain) | 98% [96, 99] | 100, 94, 100 |

- **Good recordings beat more recordings.** 30 good ones did better than the same 30 mixed with 30 faulty ones.
- **Repair did not beat leaving out** here. It may matter when recordings are scarcer; this was not tested.
- The check was graded on 300 new recordings: 148 of 150 faulty ones were found and named correctly. It missed two pauses
  and flagged none of the 150 good ones.

**A guess that did not hold.** An early pilot without sensor noise had one-step prediction near 10%, and it rose far above
that once noise was added. One guess was that the teacher's trembling hand teaches recovery from small errors.
Training on a steady hand (60 demonstrations, sensors still noisy) gave 89% against 91% with trembling: no real difference.
So the tremor is not the reason. The pilot used other settings too, and the cause is still open.

## Limits

- Simulation only; nothing here ran on a real robot.
- The policies read joint angles and the cube's position. There are no cameras, which makes the task much easier.
- One task, a scripted teacher, and small networks. Diffusion was not tuned as far as it could be, so its lower score is not a verdict on the method.
- The planted faults are fairly large and were known when the check was written. Real ones will be subtler.

## Sources

ACT: Zhao et al., 2023, *Learning Fine-Grained Bimanual Manipulation with Low-Cost Hardware*.
Diffusion policy: Chi et al., 2023. Robot model: `gym-aloha` (Apache-2.0), loaded from the installed package and not copied here.
