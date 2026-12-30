"""Where the head goes during a get-up from the back, and why.

  python scripts/eval_rise_head.py <model.pt> [...] [--num-envs 64]

From flat on the back (default joints, rolled up to +-90 deg). Time is counted from the first step the trunk tilt drops under
70 deg for good (the duck then stands within 3 s). Medians over the ducks, by time: tilt, gx (+ = face down), head and neck
angle and target, what Yanke's network would command on the same observation, the lowest point of the head over the floor
(mm), and how far the centre of mass is ahead of the middle of the feet (mm, along the duck's heading).
"""
import argparse, math, torch, mujoco
from dataclasses import asdict, replace
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.registry import load_rl_cfg, load_runner_cls
from mjlab.utils.lab_api.math import quat_apply
from mjlab_microduck.tasks.microduck_hd1910_env_cfg import HD1910_M6_JSON
from mjlab_microduck.tasks import microduck_hd1910_velstand_env_cfg as V

TASK = "Mjlab-VelStand-Flat-Backlash-MicroDuck-HD1910"
ap = argparse.ArgumentParser(); ap.add_argument("checkpoints", nargs="+"); ap.add_argument("--num-envs", type=int, default=64)
ap.add_argument("--friction", type=float, default=None, help="foot friction for every duck (default: the env's own draw)")
a = ap.parse_args(); N = a.num_envs
cfg = V.make_microduck_hd1910_velstand_env_cfg(play=True, servo_json=str(HD1910_M6_JSON), delay_lags=(2, 10), limb_floor=True, run_speed=True)
cfg.scene.num_envs = N; cfg.events.pop("push_robot", None); cfg.curriculum = {}
ev = cfg.events["random_prone_init"]
cfg.events["random_prone_init"] = replace(ev, func=V.prone_init_back_mix, params={**ev.params, "prone_prob": 1.0, "face_down_prob": 0.0, "crouch_prob": 0.0, "roll_max": math.pi / 2, "joint_frac": 0.0, "joint_span": 0.0})
if a.friction is not None: cfg.events["foot_friction"].params = {**cfg.events["foot_friction"].params, "ranges": (a.friction, a.friction)}
print("foot friction", cfg.events["foot_friction"].params.get("ranges"))
cfg.terminations = {k: v for k, v in cfg.terminations.items() if k in ("nan_state",)}; cfg.episode_length_s = 1e6
tw = cfg.commands["twist"]; tw.heading_command = False; tw.ranges.heading = None; tw.resampling_time_range = (1e6, 1e6)
for n in ("head_pose", "body_pose"):
    cfg.commands[n].ranges = tuple((0.0, 0.0) for _ in cfg.commands[n].ranges); cfg.commands[n].resampling_time_range = (1e6, 1e6)
env = ManagerBasedRlEnv(cfg, device="cuda:0"); agent = load_rl_cfg(TASK); w = RslRlVecEnvWrapper(env, clip_actions=agent.clip_actions)
runner = load_runner_cls(TASK)(w, asdict(agent), device="cuda:0"); robot = env.scene["robot"]; term = env.command_manager.get_term("twist"); dt = env.step_dt
m = env.sim.mj_model; D = env.device; ids = V._servo_ids(env); names = list(robot.body_names)
hb = [b for b in names if b in ("jaw_soft", "yaw_roll_motion")]; pts = []
for b in hb:
    bid = next(i for i in range(m.nbody) if m.body(i).name.split("/")[-1] == b); P = []
    for g in range(m.ngeom):
        if m.geom_bodyid[g] == bid and m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH and m.geom_contype[g] + m.geom_conaffinity[g] > 0:
            q = m.geom_dataid[g]; v = torch.tensor(m.mesh_vert[m.mesh_vertadr[q]:m.mesh_vertadr[q] + m.mesh_vertnum[q]], dtype=torch.float32)
            R = torch.zeros(9, dtype=torch.float64).numpy(); mujoco.mju_quat2Mat(R, m.geom_quat[g])
            P.append(v @ torch.tensor(R.reshape(3, 3), dtype=torch.float32).T + torch.tensor(m.geom_pos[g], dtype=torch.float32))
    if P: P = torch.cat(P); pts.append((names.index(b), P[:: max(1, len(P) // 300)].to(D)))
print("head collision bodies", hb, [len(p) for _, p in pts])
feet = [robot.site_names.index(n) for n in ("left_foot", "right_foot")]
mass = env.sim.model.body_mass[:, robot.indexing.body_ids]
for path in a.checkpoints:
    runner.load(path, load_cfg={"actor": True}, strict=True, map_location="cuda:0"); pol = runner.get_inference_policy(device="cuda:0")
    H = []; F = []; L = None
    with torch.inference_mode():
        torch.manual_seed(0); env.reset(seed=0); obs = w.get_observations()
        for s in range(round(8 / dt)):
            term.vel_command_b[:] = 0.0; term.is_standing_env[:] = True
            V.yanke_teacher(env); o = env.obs_buf["actor"].clone(); o[:, 6:20] += env._yanke_shift; o[:, 34:48] += env._yanke_shift; o[:, 51:61] = 0
            ty = env._yanke_home + env._yanke_teacher(o); act = pol(obs); obs, *_ = w.step(act)
            tg = robot.data.default_joint_pos[:, ids] + env.action_manager.action; q = robot.data.joint_pos[:, ids]
            g = robot.data.projected_gravity_b; tilt = torch.rad2deg(torch.acos((-g[:, 2]).clamp(-1, 1)))
            low = torch.full((N,), 9.0, device=D)
            for bi, P in pts:
                z = quat_apply(robot.data.body_link_quat_w[:, bi, None].expand(N, len(P), 4), P[None].expand(N, -1, -1))[..., 2] + robot.data.body_link_pos_w[:, bi, 2:3]
                low = torch.minimum(low, z.amin(1))
            com = (robot.data.body_com_pos_w * mass[..., None]).sum(1) / mass.sum(1, keepdim=True)
            fp = robot.data.site_pos_w[:, feet]; L = fp.clone() if L is None else L
            F.append((((fp - L)[..., :2].norm(dim=-1)) * (fp[..., 2] < fp[..., 2].amin(1, keepdim=True) + 0.004)).amax(1).cpu() * 1e3); L = fp.clone()
            f = fp.mean(1); h = robot.data.heading_w
            ahead = (com[:, 0] - f[:, 0]) * torch.cos(h) + (com[:, 1] - f[:, 1]) * torch.sin(h)
            H.append(torch.stack([tilt, g[:, 0], *torch.rad2deg(torch.stack([q[:, 6], tg[:, 6], ty[:, 6], q[:, 5], tg[:, 5], ty[:, 5]])), low * 1e3, ahead * 1e3], 1).cpu())
    H = torch.stack(H); up = H[..., 0] < 70; T0 = []
    for e in range(N):
        dn = (~up[:, e]).nonzero(); t = int(dn[-1]) + 1 if len(dn) else 0
        T0.append(t if 16 <= t < len(H) - 100 else -1)
    k = [e for e in range(N) if T0[e] > 0]; tag = path.split("/")[-1]
    print(f"RISE {tag}: {len(k)}/{N} ducks; face down (gx>0.3) at the start of the rise: {100*sum(H[T0[e], e, 1] > .3 for e in k)/max(len(k),1):.0f} %; head touching (<3 mm) in the 0.2 s before: {100*sum(H[T0[e]-10:T0[e]+1, e, 8].min() < 3 for e in k)/max(len(k),1):.0f} %")
    F = torch.stack(F); print("   lowest foot's travel from 0.2 s into the rise to 1.0 s: median %.0f mm, 90 %% %.0f mm" % tuple(torch.stack([F[T0[e]+10:T0[e]+50, e].sum() for e in k]).quantile(torch.tensor([.5, .9])).tolist()))
    st = (H[-1, :, 0] < 30); print("   standing at 8 s: %.0f %%, median time to the last rise %.2f s" % (100 * st.float().mean(), sorted(T0[e] for e in k)[len(k)//2] * dt))
    print("   t s | tilt    gx | head  told Yanke | neck  told Yanke | head low mm | CoM ahead mm")
    for off in list(range(-15, 16, 3)) + [20, 30, 45, 60, 90]:
        v = torch.stack([H[T0[e] + off, e] for e in k]).median(0).values.tolist()
        print("  %+.2f | %4.0f %+.2f | %4.0f %5.0f %5.0f | %4.0f %5.0f %5.0f | %6.0f | %+6.0f" % (off * dt, *v))
env.close()
