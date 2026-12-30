"""Gait numbers of walk recordings, real (deploy/record.py) or sim (sim_walk.py), side by side.

    python3 scripts/walk_compare.py real.jsonl:35-50 real.jsonl:55-80 sim.jsonl:5-20 ...
Each argument is a file and a time window in seconds from its start.
"""
import json
import sys

import numpy as np

REAL = ['l_yaw', 'l_roll', 'l_pitch', 'l_knee', 'l_ankle', 'neck', 'head_p', 'head_y', 'head_r', 'mouth',
        'r_yaw', 'r_roll', 'r_pitch', 'r_knee', 'r_ankle']
SHOW = ['l_pitch', 'l_knee', 'l_ankle', 'neck', 'head_p', 'head_r', 'l_roll']


def load(path):
    rows = [json.loads(line) for line in open(path)]
    rows = [r for r in rows if 'q' in r and r.get('policy') == 'walk']
    t = np.array([r['t'] for r in rows]); t -= t[0]
    q = np.degrees(np.array([r['q'] for r in rows])); tg = np.degrees(np.array([r['tgt'] for r in rows]))
    if q.shape[1] == 14:                       # sim: no mouth
        q = np.insert(q, 9, 0.0, axis=1); tg = np.insert(tg, 9, 0.0, axis=1)
    g = np.array([r['g'] for r in rows]); gy = np.degrees(np.array([r['gyro'] for r in rows]))
    return t, q, tg, g, gy


def measures(path, a, b):
    t, q, tg, g, gy = load(path)
    m = (t >= a) & (t < b)
    tt = np.arange(a, b, 0.04)
    i_knee = REAL.index('l_knee')
    x = np.interp(tt, t[m], tg[m, i_knee]); X = np.fft.rfft(x - x.mean()); f = np.fft.rfftfreq(len(x), 0.04)
    k = np.argmax(np.abs(X[3:])) + 3
    out = {'gait_hz': f[k]}
    for n in SHOW:
        i = REAL.index(n)
        x = np.interp(tt, t[m], tg[m, i]); y = np.interp(tt, t[m], q[m, i])
        X = np.fft.rfft(x - x.mean()); Y = np.fft.rfft(y - y.mean())
        out[n] = dict(tgt_std=x.std(), q_std=y.std(), err_std=(y - x).std(), gain=abs(Y[k]) / max(abs(X[k]), 1e-9),
                      lag=-np.angle(Y[k] / X[k]) / (2 * np.pi * f[k]) * 1000)
    pitch = np.degrees(np.arctan2(-g[m, 0], -g[m, 2])); roll = np.degrees(np.arctan2(g[m, 1], -g[m, 2]))
    out['trunk'] = dict(pitch=pitch.mean(), pitch_std=pitch.std(), roll_std=roll.std(),
                        gyro_x=gy[m, 0].std(), gyro_y=gy[m, 1].std())
    # target jumps per step: how jerky the commands are
    out['step'] = np.abs(np.diff(tg[m][:, [2, 3, 4, 12, 13, 14]], axis=0)).mean()
    out['neck_step'] = np.abs(np.diff(tg[m][:, 5])).mean()
    return out


cols = []
for arg in sys.argv[1:]:
    path, win = arg.rsplit(':', 1)
    a, b = map(float, win.split('-'))
    cols.append((path.split('/')[-1].replace('.jsonl', '') + f'@{win}', measures(path, a, b)))
w = 22
print(''.ljust(26) + ''.join(n[:w].rjust(w) for n, _ in cols))
print('gait Hz'.ljust(26) + ''.join(f"{c['gait_hz']:{w}.2f}" for _, c in cols))
print('leg target jump °/step'.ljust(26) + ''.join(f"{c['step']:{w}.2f}" for _, c in cols))
print('neck target jump °/step'.ljust(26) + ''.join(f"{c['neck_step']:{w}.2f}" for _, c in cols))
for key in ('pitch', 'pitch_std', 'roll_std', 'gyro_x', 'gyro_y'):
    print(f'trunk {key}'.ljust(26) + ''.join(f"{c['trunk'][key]:{w}.1f}" for _, c in cols))
for n in SHOW:
    for key in ('tgt_std', 'q_std', 'err_std', 'gain', 'lag'):
        fmt = '.2f' if key == 'gain' else '.0f' if key == 'lag' else '.1f'
        print(f'{n} {key}'.ljust(26) + ''.join(f"{c[n][key]:{w}{fmt}}" for _, c in cols))
