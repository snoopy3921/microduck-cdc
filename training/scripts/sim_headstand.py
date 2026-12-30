"""The headstand policy from standing starts, scored like a recording of the real duck.

  python scripts/sim_headstand.py <model.pt> [--lags 2 14] [--beak-g 0] [--volts 6.4 8.3] [--com-y-mm 0] [--head-friction F]

Prints the share that reached the head, how long they held (off the pose by > 35 deg ends it), which way they fell, and per
joint the median angle, target, and their spread while holding.
"""
import argparse, math, time, mujoco, torch, numpy as np
from dataclasses import asdict, replace
from copy import deepcopy
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.registry import load_rl_cfg, load_runner_cls
from mjlab_microduck.tasks import microduck_hd1910_headstand_env_cfg as H
from mjlab_microduck.tasks.microduck_hd1910_velstand_env_cfg import _servo_ids
ap = argparse.ArgumentParser(); ap.add_argument("ckpt"); ap.add_argument("--num-envs", type=int, default=64)
ap.add_argument("--lags", type=int, nargs=2, default=(2, 14)); ap.add_argument("--beak-g", type=float, default=0.0)
ap.add_argument("--volts", type=float, nargs=2); ap.add_argument("--com-y-mm", type=float, default=0.0)
ap.add_argument("--head-friction", type=float); ap.add_argument("--name", default="base"); ap.add_argument("--dump"); ap.add_argument("--bump", type=float, nargs=4, help="x y z (head frame, m) and radius: a small ball under the head, so it rocks on a point")
ap.add_argument("--bias-deg", type=float, help="joint zero errors, +- this much"); ap.add_argument("--soft", type=float, help="time constant of the head contact, s")
for o in ("base_ang_vel", "projected_gravity", "joint_vel", "joint_pos"): ap.add_argument("--" + o, type=int, help="observation lag, 20 ms steps")
ap.add_argument("--noise", type=float, default=1.0, help="scale on the gyro and gravity noise")
a = ap.parse_args(); N = a.num_envs; TASK = "Mjlab-Headstand-Flat-Backlash-MicroDuck-HD1910-HSLR"
cfg = H.make_hd1910_headstand_env_cfg(play=True, real_lags=True); cfg.scene.num_envs = N; cfg.curriculum = {}
cfg.terminations = {k: v for k, v in cfg.terminations.items() if k == "nan_state"}; cfg.episode_length_s = 1e6
cfg.events["set_roulade_state"].params.update(standing_prob=1.0, midroll_prob=0.0)
rb = deepcopy(cfg.scene.entities["robot"]); ch = dict(delay_min_lag=a.lags[0], delay_max_lag=a.lags[1])
if a.volts: ch["vin_range"] = tuple(a.volts)
rb.articulation.actuators = tuple(replace(x, **ch) for x in rb.articulation.actuators)
base = rb.spec_fn
def spec_fn():
    s = base(); b = {x.name: x for x in s.bodies}
    if a.beak_g:  # x up, z backwards in the head frame: at the beak, 45 mm ahead of the head's CoM
        from mjlab_microduck.robot.cdc_duck_profile import _add_point_mass
        _add_point_mass(b["jaw_soft"], a.beak_g / 1e3, np.array(b["jaw_soft"].ipos) + np.array([0, 0, -0.045]))
    if a.com_y_mm: b["trunk_base"].ipos = np.array(b["trunk_base"].ipos) + np.array([0, a.com_y_mm / 1e3, 0])
    if a.head_friction:
        for g in b["jaw_soft"].geoms: g.friction = [a.head_friction, g.friction[1], g.friction[2]]
    hg = [g for g in b["jaw_soft"].geoms if g.contype or g.conaffinity]
    if a.soft:
        for g in hg: g.solref = [a.soft, 1.0]
    if a.bump:
        g0 = hg[0]; b["jaw_soft"].add_geom(name="bump_collision", type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[a.bump[3], 0, 0], pos=a.bump[:3], contype=g0.contype, conaffinity=g0.conaffinity, condim=3, mass=0.0)
    return s
rb.spec_fn = spec_fn; cfg.scene.entities = {**cfg.scene.entities, "robot": rb}
ob = cfg.observations["actor"].terms
for o in ("base_ang_vel", "projected_gravity", "joint_vel", "joint_pos"):
    if getattr(a, o) is not None: ob[o] = deepcopy(ob[o]); ob[o].delay_min_lag = ob[o].delay_max_lag = getattr(a, o)
if a.noise != 1.0:
    for o in ("base_ang_vel", "projected_gravity"): ob[o] = deepcopy(ob[o]); ob[o].noise = replace(ob[o].noise, n_min=ob[o].noise.n_min * a.noise, n_max=ob[o].noise.n_max * a.noise)
if a.bias_deg: cfg.events["encoder_bias"].params = {**cfg.events["encoder_bias"].params, "bias_range": (-math.radians(a.bias_deg), math.radians(a.bias_deg))}
env = ManagerBasedRlEnv(cfg, device="cuda:0"); ag = load_rl_cfg(TASK); w = RslRlVecEnvWrapper(env, clip_actions=ag.clip_actions)
run = load_runner_cls(TASK)(w, asdict(ag), device="cuda:0"); run.load(a.ckpt, load_cfg={"actor": True}, strict=True, map_location="cuda:0")
pol = run.get_inference_policy(device="cuda:0"); r = env.scene["robot"]; ids = _servo_ids(env); G = []; Q = []; U = []; W = []; QB = []; GB = []; WB = []
T = torch.tensor(H.HS_GRAV, device=env.device)
with torch.inference_mode():
    torch.manual_seed(0); env.reset(seed=0); obs = w.get_observations()
    for s in range(round(6 / env.step_dt)):
        QB.append(r.data.joint_pos[:, ids].clone()); GB.append(r.data.projected_gravity_b.clone()); WB.append(r.data.root_link_ang_vel_b.clone())
        obs, *_ = w.step(pol(obs)); G.append(r.data.projected_gravity_b.clone()); Q.append(r.data.joint_pos[:, ids].clone())
        U.append(r.data.default_joint_pos[:, ids] + env.action_manager.action); W.append(r.data.root_link_ang_vel_b.clone())
if a.dump: np.savez(a.dump, q=np.degrees(torch.stack(QB).cpu().numpy()), u=np.degrees(torch.stack(U).cpu().numpy()), g=torch.stack(GB).cpu().numpy(), w=torch.stack(WB).cpu().numpy())
G, Q, U, W = (torch.stack(x) for x in (G, Q, U, W)); off = torch.rad2deg(torch.acos((G @ T).clamp(-1, 1))).cpu(); dt = env.step_dt
Q, U = torch.rad2deg(Q).cpu(), torch.rad2deg(U).cpu(); G = G.cpu(); W = torch.rad2deg(W).cpu(); S = []; end = []; fell = 0
for e in range(N):
    k = (off[:, e] < 20).nonzero()
    if not len(k): continue
    i = int(k[0]); o = (off[i:, e] > 35).nonzero(); j = i + int(o[0]) if len(o) else len(off) - 1; fell += len(o) > 0
    end.append((j - i) * dt); h = slice(i, max(j, i + 3))
    S.append((Q[h, e].mean(0), U[h, e].mean(0), U[h, e].std(0), Q[h, e].std(0), W[h, e].square().mean(0).sqrt(), (G[j, e] - T.cpu())))
M = [torch.stack([s[k] for s in S]).median(0).values for k in range(6)]
print(f"HS {a.name}: reached {len(S)}/{N}, fell {fell}, hold median {np.median(end):.2f} s, 25-75 % {np.percentile(end,25):.1f}-{np.percentile(end,75):.1f} | gyro rms {[round(x) for x in M[4].tolist()]}")
nm = "Lyaw Lroll LhipP Lknee Lank neck headP headY headR Ryaw Rroll RhipP Rknee Rank".split()
for lab, k in (("q", 0), ("tgt", 1), ("tgt std", 2), ("q std", 3)): print("HS   %-8s" % lab, " ".join(f"{n} {v:.0f}" for n, v in zip(nm, M[k].tolist())))
from mjlab.utils.lab_api.math import quat_apply_inverse
hb = r.body_names.index("jaw_soft"); hold = off[-1] < 20
m = env.sim.mj_model; bid = next(i for i in range(m.nbody) if m.body(i).name.split("/")[-1] == "jaw_soft"); P = []
for g in range(m.ngeom):
    if m.geom_bodyid[g] == bid and m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH and m.geom_contype[g] + m.geom_conaffinity[g] > 0:
        k = m.geom_dataid[g]; v = m.mesh_vert[m.mesh_vertadr[k]:m.mesh_vertadr[k] + m.mesh_vertnum[k]]; R = np.zeros(9); mujoco.mju_quat2Mat(R, m.geom_quat[g]); P.append(v @ R.reshape(3, 3).T + m.geom_pos[g])
if P and hold.any():
    P = np.concatenate(P); q = r.data.body_link_quat_w[:, hb]; dn = quat_apply_inverse(q, torch.tensor([0.0, 0, -1], device=env.device).expand(N, 3)).cpu()[hold].median(0).values.numpy()
    h = P @ dn; c = P[h > h.max() - 0.001]; print("HS patch: down in head frame", dn.round(3), "centre", c.mean(0).round(4), "size mm", (np.ptp(c, 0) * 1e3).round(), "verts", len(c))
env.close()
