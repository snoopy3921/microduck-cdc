"""Open-loop: feed the real duck's servo targets into the sim duck, compare joints and tilt.

  python scripts/replay_targets.py <recording.jsonl> <luwu|ftservo> <lag 5ms steps> [start_s] [seconds] [--out file.json]

Default start: the first stand_test attempt, 1.4 s. Writes the sim and real joints to a JSON
(see sim2real_report.py for the comparison).
"""
import json, math, sys, time
import numpy as np, torch
import pathlib
src = (pathlib.Path(__file__).resolve().parent / 'twin_view.py').read_text()
exec(src[:src.index('def main()')])
OUT = sys.argv.pop(sys.argv.index('--out') + 1) if '--out' in sys.argv else f'replay_{sys.argv[2]}_L{sys.argv[3]}.json'
if '--out' in sys.argv: sys.argv.remove('--out')
rec, servo, lag = sys.argv[1], sys.argv[2], int(sys.argv[3])
rows = [json.loads(l) for l in open(rec) if '"q"' in l]
if len(sys.argv) > 4:  # start time, seconds from the recording's first sample
    i0 = next(i for i, r in enumerate(rows) if r['t'] - rows[0]['t'] >= float(sys.argv[4]))
else:
    i0 = next(i for i, r in enumerate(rows) if r['policy'] == 'stand_test')
seg = [r for r in rows[i0 - 1:] if r['t'] - rows[i0]['t'] < (float(sys.argv[5]) if len(sys.argv) > 5 else 1.4)]
t0 = rows[i0]['t']
opts = {} if servo == 'luwu' else {'servo_json': FTSERVO_HD1910_JSON}
env = ManagerBasedRlEnv(nominal_cfg(opts, lag), device='cuda:0')
env.reset()
robot = env.scene['robot']
names = robot.joint_names
real_idx = [i for i, n in enumerate(REAL_JOINTS) if n is not None]
servos = robot.find_joints(r'^(?!passive_).*')[0]
servo_names = [names[s] for s in servos]
act_of_real = [servo_names.index(REAL_JOINTS[i]) for i in real_idx]  # action slot per real joint
sim_joint = [names.index(REAL_JOINTS[i]) for i in real_idx]
default = robot.data.default_joint_pos[0][servos].cpu().numpy()
scale = ROBOTD_ACTION_SCALE
start = seg[0]
ids = torch.arange(2, device=env.device)
def put_pose(st):
    pose = torch.cat([robot.data.root_link_pos_w, robot.data.root_link_quat_w], -1).clone()
    pose[:, :2] = env.scene.env_origins[:, :2]
    pose[:, 2] = 0.12
    pose[:, 3:7] = torch.tensor(quat_from_gravity(st['g']), device=env.device)
    robot.write_root_link_pose_to_sim(pose, env_ids=ids)
    robot.write_root_link_velocity_to_sim(torch.zeros(2, 6, device=env.device), env_ids=ids)
    q = robot.data.joint_pos.clone(); q[:] = 0
    q[:, sim_joint] = torch.tensor([st['q'][i] for i in real_idx], device=env.device, dtype=q.dtype)
    robot.write_joint_state_to_sim(q, torch.zeros_like(q), env_ids=ids)
def action_for(tgt):
    a = np.zeros(len(servos))
    for k, i in enumerate(real_idx):
        a[act_of_real[k]] = (tgt[i] - default[act_of_real[k]]) / scale
    return torch.tensor(a, device=env.device, dtype=torch.float32).repeat(2, 1)
# settle 0.5 s holding the start pose (real held pose = its own q)
put_pose(start)
hold = action_for(start['q'])
for _ in range(25):
    put_pose(start) if _ < 5 else None
    env.step(hold)
ts = np.array([r['t'] - t0 for r in seg])
out = []
for k in range(int(round((ts[-1] if len(ts) else 1.4) / 0.02))):
    t = k * 0.02
    j = max(0, np.searchsorted(ts, t, side='right') - 1)
    tgt = seg[j]['tgt'] if seg[j]['tgt'] else start['q']
    env.step(action_for(tgt))
    q = robot.data.joint_pos[0][sim_joint].cpu().numpy()
    g = robot.data.projected_gravity_b[0].cpu().numpy()
    out.append({'t': t + 0.02, 'q': q.tolist(), 'g': g.tolist()})
json.dump({'servo': servo, 'lag': lag, 'sim': out,
           'real': [{'t': r['t'] - t0, 'q': [r['q'][i] for i in real_idx], 'g': r['g'], 'tgt': [r['tgt'][i] for i in real_idx] if r['tgt'] else None} for r in seg]},
          open(OUT, 'w'))
print('done', servo, lag)
