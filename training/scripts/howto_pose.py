"""Pictures for the person at the duck: what pose to put it in for a measurement. One PNG, one panel per step.

    MUJOCO_GL=egl uv run python scripts/howto_pose.py --out howto.png
"""
import argparse, json
import numpy as np, mujoco
from PIL import Image, ImageDraw, ImageFont

XML = 'src/mjlab_microduck/robot/microduck/robot_allcollisions_backlash.xml'
N15 = ['left_hip_yaw','left_hip_roll','left_hip_pitch','left_knee','left_ankle','neck_pitch','head_pitch','head_yaw','head_roll','mouth',
       'right_hip_yaw','right_hip_roll','right_hip_pitch','right_knee','right_ankle']
HOME = dict(zip([n for n in N15 if n != 'mouth'], [0, -0.087, -0.428, -0.005, 0.453, 0.569, 0.349, 0, 0, 0, 0.087, 0.428, 0.005, -0.453]))
FONT = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf', 17)
BOLD = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf', 20)


def build(arrow):
    spec = mujoco.MjSpec.from_file(XML)
    w = spec.worldbody
    w.add_geom(type=mujoco.mjtGeom.mjGEOM_PLANE, size=[1, 1, 0.1], rgba=[0.8, 0.8, 0.78, 1])
    w.add_light(pos=[0.3, -0.6, 1.2], dir=[-0.2, 0.5, -1])
    if arrow:  # a hand pressing down on the trunk: red shaft and head, attached to the trunk
        t = spec.body('trunk_base')
        t.add_geom(type=mujoco.mjtGeom.mjGEOM_CAPSULE, fromto=[-0.03, 0, 0.13, -0.03, 0, 0.06], size=[0.005, 0, 0], rgba=[0.85, 0.1, 0.1, 1], contype=0, conaffinity=0, mass=0)
        t.add_geom(type=mujoco.mjtGeom.mjGEOM_ELLIPSOID, pos=[-0.03, 0, 0.053], size=[0.013, 0.013, 0.009], rgba=[0.85, 0.1, 0.1, 1], contype=0, conaffinity=0, mass=0)
    spec.visual.global_.offwidth = 800; spec.visual.global_.offheight = 800
    return spec.compile()


def settle(m, q, start_R, seconds=3.0):
    d = mujoco.MjData(m)
    for j in range(m.njnt):
        if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE:
            v = q.get(mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j), 0.0)
            m.jnt_range[j] = [v - 1e-4, v + 1e-4]; m.jnt_limited[j] = 1; m.dof_damping[m.jnt_dofadr[j]] = 50
            d.qpos[m.jnt_qposadr[j]] = v
    quat = np.zeros(4); mujoco.mju_mat2Quat(quat, np.asarray(start_R, float).flatten()); d.qpos[3:7] = quat; d.qpos[2] = 0.2
    for _ in range(int(seconds / m.opt.timestep)): mujoco.mj_step(m, d)
    return d


def stand(m, q):
    """Kinematic: joints at q, trunk turned so the left sole lies flat, lowest sole point on the floor."""
    d = mujoco.MjData(m)
    for n, v in q.items():
        j = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n)
        if j >= 0: d.qpos[m.jnt_qposadr[j]] = v
    d.qpos[3:7] = [1, 0, 0, 0]; mujoco.mj_kinematics(m, d)
    gi = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, 'left_foot_collision')
    k = int(np.argmin(m.geom_size[gi])); n = d.geom_xmat[gi].reshape(3, 3)[:, k]; n = n * np.sign(n[2])
    axis = np.cross(n, [0, 0, 1.0]); s = np.linalg.norm(axis); ang = np.arctan2(s, n[2])
    quat = np.zeros(4); mujoco.mju_axisAngle2Quat(quat, axis / s if s > 1e-9 else np.array([0, 1.0, 0]), ang); d.qpos[3:7] = quat
    mujoco.mj_kinematics(m, d)
    lo = 1e9
    for name in ('left_foot_collision', 'right_foot_collision'):
        g = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, name); mid = m.geom_dataid[g]
        v = m.mesh_vert[m.mesh_vertadr[mid]:m.mesh_vertadr[mid] + m.mesh_vertnum[mid]]
        lo = min(lo, (d.geom_xpos[g] + v @ d.geom_xmat[g].reshape(3, 3).T)[:, 2].min())
    d.qpos[2] -= lo; mujoco.mj_forward(m, d)
    return d


def shot(m, d, azimuth, elevation, distance, title, lines):
    r = mujoco.Renderer(m, 520, 560)
    cam = mujoco.MjvCamera(); cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.lookat[:] = d.xpos[1] + [0, 0, -0.02]; cam.azimuth = azimuth; cam.elevation = elevation; cam.distance = distance
    r.update_scene(d, camera=cam); img = Image.fromarray(r.render()); r.close()
    out = Image.new('RGB', (520, 560 + 30 + 26 * len(lines)), 'white'); out.paste(img, (0, 30))
    dr = ImageDraw.Draw(out); dr.text((12, 4), title, fill=(0, 0, 0), font=BOLD)
    for i, l in enumerate(lines): dr.text((12, 596 + 26 * i), l, fill=(30, 30, 30), font=FONT)
    return out


ap = argparse.ArgumentParser(); ap.add_argument('--limp', help='a recording of the limp duck, for its leg pose lying down')
ap.add_argument('--out', required=True); a = ap.parse_args()
limp = HOME
if a.limp:
    S = [r for r in (json.loads(l) for l in open(a.limp) if l.strip()) if 'q' in r]
    limp = dict(zip(N15, np.mean([r['q'] for r in S], 0)))
panels = []
m = build(False)   # 1: on its right side: trunk y axis up
d = settle(m, limp, np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]]).T)
panels.append(shot(m, d, 150, -70, 0.5, '1. Nằm nghiêng (bên phải xuống)', [
    'Vịt thả lỏng, nằm nghiêng sát sàn phẳng.', 'Thân áp sàn, bỏ tay ra.', 'Rồi nhắn "ghi" (10 giây).']))
m = build(True)    # 2: standing at HOME, pressed down
d = stand(m, HOME)
panels.append(shot(m, d, 90, -8, 0.55, '2. Đứng HOME, ấn nhẹ thân (mũi tên)', [
    'Bấm "Bật" (KHÔNG bật thăng bằng).', 'Cầm THÂN, đặt đứng, ấn nhẹ xuống.', 'Mũi + gót hai chân chạm sàn. Nhắn "ghi".']))
W = sum(p.width for p in panels) + 10 * (len(panels) - 1); H = max(p.height for p in panels)
out = Image.new('RGB', (W, H), 'white'); x = 0
for p in panels: out.paste(p, (x, 0)); x += p.width + 10
out.save(a.out); print('saved', a.out)
