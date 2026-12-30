"""Standing pose, real against sim, front and side views, one PNG.

    MUJOCO_GL=egl .venv/bin/python scripts/render_stand.py REAL.jsonl T_FROM T_TO SIM_STAND.jsonl --out stand.png

Real: mean joints of the window, trunk tilted as the IMU says. Hip rolls are drawn as they physically
are: the zeros moved 5 deg inward on 2026-12-24 (calibration 2035->2092, 2103->2046), so each leg
stands 5 deg further in than the encoder says (HIP_ROLL_SHIFT_DEG). Sim: last second of a sim_walk run
(14 joints, no mouth), its own gravity reading.
"""
import argparse, json, math
import numpy as np, mujoco
from PIL import Image, ImageDraw, ImageFont

XML = 'src/mjlab_microduck/robot/microduck/robot_allcollisions_backlash.xml'
N15 = ['left_hip_yaw', 'left_hip_roll', 'left_hip_pitch', 'left_knee', 'left_ankle', 'neck_pitch', 'head_pitch', 'head_yaw',
       'head_roll', 'mouth', 'right_hip_yaw', 'right_hip_roll', 'right_hip_pitch', 'right_knee', 'right_ankle']
N14 = [n for n in N15 if n != 'mouth']
HIP_ROLL_SHIFT_DEG = {'left_hip_roll': -5.0, 'right_hip_roll': +5.0}  # physical = encoder + this
FONT = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf', 16)
BOLD = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf', 19)


def build():
    spec = mujoco.MjSpec.from_file(XML)
    w = spec.worldbody
    w.add_geom(type=mujoco.mjtGeom.mjGEOM_PLANE, size=[1, 1, 0.1], rgba=[0.8, 0.8, 0.78, 1])
    w.add_light(pos=[0.3, -0.6, 1.2], dir=[-0.2, 0.5, -1])
    spec.visual.global_.offwidth = 800; spec.visual.global_.offheight = 800
    return spec.compile()


def pose(m, q, g_body):
    """Joints at q, trunk turned so the body-frame gravity g_body points down, lowest sole point on the floor."""
    d = mujoco.MjData(m)
    for n, v in q.items():
        j = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n)
        if j >= 0: d.qpos[m.jnt_qposadr[j]] = v
    g = np.asarray(g_body, float); g /= np.linalg.norm(g)
    axis = np.cross(g, [0, 0, -1.0]); s = np.linalg.norm(axis); ang = math.atan2(s, -g[2])
    quat = np.zeros(4); mujoco.mju_axisAngle2Quat(quat, axis / s if s > 1e-9 else np.array([1.0, 0, 0]), ang)
    d.qpos[3:7] = quat; mujoco.mj_kinematics(m, d)
    lo, soles = 1e9, {}
    for name in ('left_foot_collision', 'right_foot_collision'):
        gid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, name); mid = m.geom_dataid[gid]
        v = m.mesh_vert[m.mesh_vertadr[mid]:m.mesh_vertadr[mid] + m.mesh_vertnum[mid]]
        pts = d.geom_xpos[gid] + v @ d.geom_xmat[gid].reshape(3, 3).T
        lo = min(lo, pts[:, 2].min()); soles[name] = pts
    d.qpos[2] -= lo; mujoco.mj_forward(m, d)
    # how far each sole's inner and outer edge sit above the floor (mm): a tilted foot stands on one edge
    tilt = {}
    for name, pts in soles.items():
        p = pts.copy(); p[:, 2] -= lo
        y = p[:, 1]; inner = (y < np.percentile(y, 15)) if name.startswith('left') else (y > np.percentile(y, 85))
        outer = (y > np.percentile(y, 85)) if name.startswith('left') else (y < np.percentile(y, 15))
        tilt[name.split('_')[0]] = (p[inner, 2].min() * 1000, p[outer, 2].min() * 1000)
    return d, tilt


def shot(m, d, azimuth, title, lines):
    r = mujoco.Renderer(m, 420, 460)
    cam = mujoco.MjvCamera(); cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.lookat[:] = d.xpos[1] + [0, 0, -0.03]; cam.azimuth = azimuth; cam.elevation = -5; cam.distance = 0.5
    r.update_scene(d, camera=cam); img = Image.fromarray(r.render()); r.close()
    out = Image.new('RGB', (420, 460 + 30 + 22 * len(lines)), 'white'); out.paste(img, (0, 30))
    dr = ImageDraw.Draw(out); dr.text((10, 4), title, fill=(0, 0, 0), font=BOLD)
    for i, l in enumerate(lines): dr.text((10, 494 + 22 * i), l, fill=(30, 30, 30), font=FONT)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('real'); ap.add_argument('t_from', type=float); ap.add_argument('t_to', type=float)
    ap.add_argument('sim'); ap.add_argument('--out', required=True); ap.add_argument('--no-shift', action='store_true')
    a = ap.parse_args()
    rows = [r for r in (json.loads(l) for l in open(a.real) if l.strip()) if 'policy' in r]
    t0 = rows[0]['t']; w = [r for r in rows if a.t_from <= r['t'] - t0 <= a.t_to]
    qr = dict(zip(N15, np.mean([r['q'] for r in w], 0))); gr = np.mean([r['g'] for r in w], 0)
    if not a.no_shift:
        for n, dd in HIP_ROLL_SHIFT_DEG.items(): qr[n] += math.radians(dd)
    s = [json.loads(l) for l in open(a.sim)][1:]
    s = s[-50:]; qs = dict(zip(N14, np.mean([r['q'] for r in s], 0))); gs = np.mean([r['g'] for r in s], 0)
    m = build(); panels = []
    for label, q, g in (('THẬT (vịt bây giờ)', qr, gr), ('SIM', qs, gs)):
        d, tilt = pose(m, q, g)
        pitch = math.degrees(math.atan2(-g[0], -g[2])); roll = math.degrees(math.atan2(g[1], -g[2]))
        deg = lambda n: math.degrees(q[n])
        info = [f'thân nghiêng tới {-pitch:+.1f}°, ngang {roll:+.1f}°',
                f'hip roll trái/phải {deg("left_hip_roll"):+.0f}° / {deg("right_hip_roll"):+.0f}°',
                f'mép trong/ngoài bàn chân cách sàn (mm):',
                f'  trái {tilt["left"][0]:.1f} / {tilt["left"][1]:.1f}   phải {tilt["right"][0]:.1f} / {tilt["right"][1]:.1f}']
        panels.append(shot(m, d, 180, f'{label}: trước', info))
        panels.append(shot(m, d, 90, f'{label}: ngang', [f'cổ {deg("neck_pitch"):+.0f}°, đầu {deg("head_pitch"):+.0f}°',
                                                           f'hip pitch {deg("left_hip_pitch"):+.0f}° / {deg("right_hip_pitch"):+.0f}°',
                                                           f'gối {deg("left_knee"):+.0f}° / {deg("right_knee"):+.0f}°',
                                                           f'cổ chân {deg("left_ankle"):+.0f}° / {deg("right_ankle"):+.0f}°']))
    W = sum(p.width for p in panels) + 8 * (len(panels) - 1); H = max(p.height for p in panels)
    out = Image.new('RGB', (W, H), 'white'); x = 0
    for p in panels: out.paste(p, (x, 0)); x += p.width + 8
    out.save(a.out); print('saved', a.out)


if __name__ == '__main__':
    main()
