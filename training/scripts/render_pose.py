"""Render duck poses side by side (side view) to one PNG: sim settled HOME vs real recorded frames.

    MUJOCO_GL=egl python scripts/render_pose.py --sim ../_local/getup/sim_home_luwu.npz \
        --real ../_local/getup/home_neck2000.jsonl:0.3 ../_local/getup/home_neck2000.jsonl:13.0 --out pose.png
"""
import argparse, json, math
import numpy as np, mujoco
from PIL import Image, ImageDraw

XML = 'src/mjlab_microduck/robot/microduck/robot_allcollisions_backlash.xml'
N15 = ['left_hip_yaw','left_hip_roll','left_hip_pitch','left_knee','left_ankle','neck_pitch','head_pitch','head_yaw','head_roll','mouth',
       'right_hip_yaw','right_hip_roll','right_hip_pitch','right_knee','right_ankle']
N14 = [n for n in N15 if n != 'mouth']

def build():
    spec = mujoco.MjSpec.from_file(XML)
    w = spec.worldbody
    w.add_geom(type=mujoco.mjtGeom.mjGEOM_PLANE, size=[1, 1, 0.01], rgba=[0.85, 0.85, 0.85, 1], contype=0, conaffinity=0)
    w.add_light(pos=[0, -1, 1.5], dir=[0, 0.6, -1])
    for i, x in enumerate((-0.05, 0.0, 0.05)):   # 5 cm grid marks along x to judge lean
        w.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.0008, 0.08, 0.0005], pos=[x, 0, 0.0005], rgba=[0.3, 0.3, 0.3, 1], contype=0, conaffinity=0)
    m = spec.compile()
    return m

def pose(m, d, q, names, g):
    d.qpos[:] = 0
    g = np.asarray(g, float); g /= np.linalg.norm(g)
    pitch = math.atan2(-g[0], -g[2]); roll = math.atan2(g[1], -g[2])
    # trunk orientation: gravity in trunk frame is g; rotate trunk by pitch about y and roll about x
    qy = np.array([math.cos(pitch / 2), 0, math.sin(pitch / 2), 0]); qx = np.array([math.cos(roll / 2), math.sin(roll / 2), 0, 0])
    quat = np.zeros(4); mujoco.mju_mulQuat(quat, qy, qx)
    d.qpos[3:7] = quat
    for n, v in zip(names, q):
        if n == 'mouth': continue
        d.qpos[m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n)]] = v
    mujoco.mj_kinematics(m, d)
    # check: world gravity seen in trunk frame should equal g
    R = d.xmat[1].reshape(3, 3); seen = R.T @ np.array([0, 0, -1.0])
    if np.dot(seen, g) < 0.999:  # flip pitch sign convention if needed
        qy[2] *= -1; mujoco.mju_mulQuat(quat, qy, qx); d.qpos[3:7] = quat; mujoco.mj_kinematics(m, d)
    zmin = min(d.geom_xpos[i][2] - 0.0 for i in range(m.ngeom)) if False else None
    mujoco.mj_forward(m, d)
    lo = 1e9
    for gname in ('left_foot_collision', 'right_foot_collision'):
        gi = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, gname); mid = m.geom_dataid[gi]
        v = m.mesh_vert[m.mesh_vertadr[mid]:m.mesh_vertadr[mid] + m.mesh_vertnum[mid]]
        lo = min(lo, (d.geom_xpos[gi] + v @ d.geom_xmat[gi].reshape(3, 3).T)[:, 2].min())
    d.qpos[2] -= lo
    mujoco.mj_kinematics(m, d); mujoco.mj_forward(m, d)
    return math.degrees(math.atan2(-g[0], -g[2]))

def render(m, d, label, r):
    cam = mujoco.MjvCamera(); cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.lookat[:] = [0, 0, 0.11]; cam.distance = 0.55; cam.azimuth = 90; cam.elevation = -5
    r.update_scene(d, camera=cam); img = Image.fromarray(r.render())
    ImageDraw.Draw(img).text((10, 10), label, fill=(0, 0, 0))
    return img

ap = argparse.ArgumentParser()
ap.add_argument('--sim', nargs='*', default=[]); ap.add_argument('--real', nargs='*', default=[]); ap.add_argument('--out', required=True)
a = ap.parse_args()
m = build(); d = mujoco.MjData(m); r = mujoco.Renderer(m, 480, 400)
imgs = []
for p in a.sim:
    z = np.load(p); pit = pose(m, d, z['q'], N14, z['g']); imgs.append(render(m, d, f'SIM {p.split("_")[-1][:-4]}  trunk {pit:+.1f} deg', r))
for spec in a.real:
    path, t = spec.rsplit(':', 1); t = float(t)
    S = [json.loads(l) for l in open(path)]; S = [x for x in S if 'q' in x]; t0 = S[0]['t']
    w = [x for x in S if t <= x['t'] - t0 < t + 0.4]
    q = np.mean([x['q'] for x in w], 0); g = np.mean([x['g'] for x in w], 0)
    pit = pose(m, d, q, N15, g); imgs.append(render(m, d, f'REAL t={t:.1f}s  trunk {pit:+.1f} deg', r))
W = sum(i.width for i in imgs); out = Image.new('RGB', (W, imgs[0].height), 'white'); x = 0
for i in imgs: out.paste(i, (x, 0)); x += i.width
out.save(a.out); print('saved', a.out)
