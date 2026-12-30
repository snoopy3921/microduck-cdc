"""Hold HOME on the floor in sim (no policy), as robotd's held pose does, and report the sag.

Targets stay at HOME (the walk's default pose); the duck starts there standing. Prints, after the
settle, the trunk pitch/roll, each leg/neck joint's q - target in degrees, and whether it fell, for
each servo model. Compare with a real HOME recording (deploy/record.py) via --real.

    uv run python scripts/sim_home.py --seconds 6 [--real ../_local/getup/flat3.jsonl]
"""
import argparse, json, sys
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, str(Path(__file__).resolve().parent))
from sim_walk import make_cfg  # noqa: E402
from mjlab.envs import ManagerBasedRlEnv  # noqa: E402
from mjlab_microduck.tasks.microduck_hd1910_env_cfg import HD1910_M6_JSON  # noqa: E402
from mjlab_microduck.tasks.microduck_hd1910_standup_env_cfg import FTSERVO_HD1910_JSON  # noqa: E402

N = ['Lyaw','Lroll','LhipP','Lknee','Lank','neck','head','hyaw','hroll','Ryaw','Rroll','RhipP','Rknee','Rank']
SHOW = ['LhipP','Lknee','Lank','RhipP','Rknee','Rank','Lroll','Rroll','neck','head']

def run(servo_json, seconds, delay):
    cfg = make_cfg(0.0, 0.0, 0.0, delay, servo_json)
    cfg.scene.num_envs = 1
    env = ManagerBasedRlEnv(cfg, device="cpu")
    env.reset()
    robot = env.scene["robot"]
    names = robot.joint_names
    ids = [i for i, n in enumerate(names) if not n.startswith("passive_")]
    act = torch.zeros((1, env.action_manager.total_action_dim))
    rows = []
    for k in range(int(seconds / env.step_dt)):
        env.step(act)
        q = robot.data.joint_pos[0, ids].numpy().copy()
        for i, n in enumerate(names):
            pn = "passive_" + n + "_backlash"
            if pn in names: q[ids.index(i)] += robot.data.joint_pos[0, names.index(pn)].item()
        tgt = env.action_manager.get_term("joint_pos")._processed_actions[0].numpy()
        g = robot.data.projected_gravity_b[0].numpy()
        rows.append((q, tgt, g))
    env.close()
    return rows

def summarize(label, q, tgt, g):
    pitch = np.degrees(np.arctan2(-g[:, 0], -g[:, 2])); roll = np.degrees(np.arctan2(g[:, 1], -g[:, 2]))
    e = np.degrees(q - tgt).mean(0)
    fell = np.abs(pitch).max() > 45 or np.abs(roll).max() > 45
    print(f"{label:14s} trunk pitch {pitch.mean():+6.1f} roll {roll.mean():+5.1f} {'FELL' if fell else 'ok  '}  q-tgt " +
          ' '.join(f"{n} {e[N.index(n)]:+5.1f}" for n in SHOW))

ap = argparse.ArgumentParser()
ap.add_argument("--seconds", type=float, default=6.0)
ap.add_argument("--delay-steps", type=int, default=4)
ap.add_argument("--real", nargs="*", default=[])
ap.add_argument("--save", help="save the settled sim pose (mean q, gravity) to this .npz")
a = ap.parse_args()
for path in a.real:
    R = [json.loads(l) for l in open(path) if l.startswith('{')]
    R = [r for r in R if 'q' in r and not r.get('limp')]
    P = [0,1,2,3,4,5,6,7,8,10,11,12,13,14]
    summarize("real " + Path(path).stem[:9], np.array([r['q'] for r in R])[:, P], np.array([r['tgt'] for r in R])[:, P], np.array([r['g'] for r in R]))
for label, js in (("sim luwu", str(HD1910_M6_JSON)), ("sim ftservo", FTSERVO_HD1910_JSON)):
    rows = run(js, a.seconds, a.delay_steps)[50:]
    summarize(label, np.array([r[0] for r in rows]), np.array([r[1] for r in rows]), np.array([r[2] for r in rows]))
    if a.save:
        np.savez(a.save.replace('.npz', f'_{label.split()[-1]}.npz'), q=np.array([r[0] for r in rows]).mean(0), g=np.array([r[2] for r in rows]).mean(0))
