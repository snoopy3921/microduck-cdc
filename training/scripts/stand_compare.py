"""Compare quiet standing, real vs sim: posture, sway, target chatter and its frequency."""
import json, sys, math
import numpy as np
D = math.degrees
NAMES = ['Lyaw','Lroll','LhipP','Lknee','Lank','neck','hpit','hyaw','hroll','Ryaw','Rroll','RhipP','Rknee','Rank']
REC15 = [0,1,2,3,4,5,6,7,8,10,11,12,13,14]
def load(path, t_from=None, t_to=None):
    rows = [json.loads(l) for l in open(path) if l.strip()]
    rows = [r for r in rows if 'g' in r]
    real = 'policy' in rows[0] and 'tgt' in rows[0] and len(rows[0]['q']) == 15
    if real:
        t0 = rows[0]['t']
        rows = [r for r in rows if r['policy'] == 'walk' and t_from <= r['t'] - t0 <= t_to]
        q = np.array([[r['q'][j] for j in REC15] for r in rows]); tg = np.array([[r['tgt'][j] for j in REC15] for r in rows])
        t = np.array([r['t'] for r in rows])
    else:
        rows = rows[100:]
        q = np.array([r['q'][:14] if len(r['q']) == 14 else [r['q'][j] for j in REC15] for r in rows])
        tg = np.array([r['tgt'][:14] if len(r['tgt']) == 14 else [r['tgt'][j] for j in REC15] for r in rows])
        t = np.arange(len(rows)) * 0.02
    g = np.array([r['g'] for r in rows]); gy = np.array([r['gyro'] for r in rows])
    # resample to 20 ms grid
    grid = np.arange(t[0], t[-1], 0.02)
    tgi = np.stack([np.interp(grid, t, tg[:, j]) for j in range(14)], 1)
    pitch = np.degrees(np.arctan2(-g[:, 0], -g[:, 2])); roll = np.degrees(np.arctan2(g[:, 1], -g[:, 2]))
    step = np.degrees(np.abs(np.diff(tgi, axis=0)).mean())
    legs = [2, 3, 4, 11, 12, 13]
    x = tgi[:, legs] - tgi[:, legs].mean(0)
    f = np.fft.rfftfreq(len(x), 0.02); p = (np.abs(np.fft.rfft(x, axis=0)) ** 2).sum(1); p[f < 1] = 0
    return dict(n=len(grid), pitch=(pitch.mean(), pitch.std()), roll=(roll.mean(), roll.std()),
                gyro=np.degrees(np.sqrt((gy ** 2).mean(0))), step=step, freq=f[p.argmax()],
                qmean=np.degrees(q.mean(0)), track=np.degrees(np.sqrt(((q - tg) ** 2).mean(0))))
runs = []
real = load(sys.argv[1], float(sys.argv[2]), float(sys.argv[3])); runs.append(('real', real))
for p in sys.argv[4:]:
    runs.append((p.split('/')[-1].replace('.jsonl', ''), load(p)))
print(f"{'':10s} {'s':>5s} {'pitch':>11s} {'roll':>11s} {'gyro x/y':>11s} {'chatter':>8s} {'freq':>5s}")
for n, r in runs:
    print(f"{n:10s} {r['n']*0.02:5.0f} {r['pitch'][0]:+5.1f}±{r['pitch'][1]:3.1f} {r['roll'][0]:+5.1f}±{r['roll'][1]:3.1f} {r['gyro'][0]:5.1f}/{r['gyro'][1]:4.1f} {r['step']:6.2f}°  {r['freq']:4.1f}Hz")
print("joint mean (deg):"); print(f"{'':10s} " + " ".join(f"{n:>6s}" for n in NAMES))
for n, r in runs: print(f"{n:10s} " + " ".join(f"{v:+6.1f}" for v in r['qmean']))
print("tracking rms q-tgt (deg):")
for n, r in runs: print(f"{n:10s} " + " ".join(f"{v:6.1f}" for v in r['track']))
