"""Start the velstand env from poses taken off a real robotd recording (projected gravity + joint angles) and see
whether, and how fast, a policy gets up from them.

  python scripts/eval_realpose.py <model.pt> --rec <recording.jsonl> --at 132.3 141.0 ... [--num-envs 64]

--at are seconds from the recording's start. Each env gets the pose with +-3 deg of joint noise and a random yaw,
dropped from 2 cm above ground contact, command zero, the eval_faceup env (luwu servo, 10-50 ms lag).
Real joint order (15): Lyaw Lroll LhipP Lknee Lank neck_pitch head_pitch head_yaw head_roll (9: not a policy joint)
Ryaw Rroll RhipP Rknee Rank, absolute radians.
"""
import json, math, sys, torch
argv = sys.argv[1:]
rec = argv[argv.index("--rec") + 1]; ats = []
i = argv.index("--at") + 1
while i < len(argv) and not argv[i].startswith("--"):
    ats.append(float(argv[i])); i += 1
rest = [a for k, a in enumerate(argv) if a not in ("--rec", "--at") and argv[k - 1] != "--rec" and not (k >= argv.index("--at") and k < i)]
sys.argv = [sys.argv[0]] + rest
src = open("scripts/eval_faceup.py").read().split("for path in args.checkpoints:")[0]
exec(compile(src, "eval_faceup_setup", "exec"))
rows = [json.loads(l) for l in open(rec) if '"policy"' in l and '"g"' in l]
t0 = rows[0]["t"]
REAL = ["left_hip_yaw", "left_hip_roll", "left_hip_pitch", "left_knee", "left_ankle", "neck_pitch", "head_pitch",
        "head_yaw", "head_roll", None, "right_hip_yaw", "right_hip_roll", "right_hip_pitch", "right_knee", "right_ankle"]
names = robot.joint_names
dev = env.device
def quat_from_g(g):
    g = torch.tensor(g, dtype=torch.float32); g = g / g.norm(); d = torch.tensor([0.0, 0.0, -1.0])
    ax = torch.linalg.cross(g, d); s = ax.norm(); c = float(g @ d)
    if s < 1e-6:
        return torch.tensor([1.0, 0, 0, 0]) if c > 0 else torch.tensor([0.0, 1, 0, 0])
    ax = ax / s; a = math.atan2(float(s), c)
    return torch.cat([torch.tensor([math.cos(a / 2)]), ax * math.sin(a / 2)])
def qmul(a, b):
    w1, x1, y1, z1 = a.unbind(-1); w2, x2, y2, z2 = b.unbind(-1)
    return torch.stack([w1*w2 - x1*x2 - y1*y2 - z1*z2, w1*x2 + x1*w2 + y1*z2 - z1*y2,
                        w1*y2 - x1*z2 + y1*w2 + z1*x2, w1*z2 + x1*y2 - y1*x2 + z1*w2], -1)
steps = round(SECONDS / env.step_dt)
for path in args.checkpoints:
    runner.load(path, load_cfg={"actor": True}, strict=True, map_location="cuda:0")
    pol = runner.get_inference_policy(device="cuda:0"); out = []
    for at in ats:
        r = min(rows, key=lambda r: abs(r["t"] - t0 - at))
        torch.manual_seed(0)
        with torch.inference_mode():
            env.reset(seed=0)
            q = robot.data.default_joint_pos.clone()
            for k, n in enumerate(REAL):
                if n is not None:
                    q[:, names.index(n)] = r["q"][k]
            q += torch.randn_like(q) * math.radians(float(__import__("os").environ.get("NOISE_DEG", "3")))
            robot.write_joint_state_to_sim(q, torch.zeros_like(q))
            base = quat_from_g(r["g"]).to(dev)
            yaw = torch.rand(N, device=dev) * 2 * math.pi
            qy = torch.stack([torch.cos(yaw / 2), torch.zeros_like(yaw), torch.zeros_like(yaw), torch.sin(yaw / 2)], 1)
            env.sim.data.qpos[:, 3:7] = qmul(qy, base.expand(N, 4))
            env.sim.data.qvel[:, :6] = 0
            env.sim.data.qpos[:, 2] = float(__import__("os").environ.get("Z0", "0.3"))
            env.sim.forward()
            # lower until the lowest geom is 2 cm above the floor
            zmin = env.sim.data.geom_xpos[:, :, 2].min(dim=1).values if hasattr(env.sim.data, "geom_xpos") else None
            if zmin is not None:
                env.sim.data.qpos[:, 2] -= (zmin - float(__import__("os").environ.get("DROP_M", "0.03")))
                env.sim.forward()
            if __import__("os").environ.get("SEED_ACTION"):  # last action = the real duck's last targets
                term = list(env.action_manager._terms.values())[0]
                jn = getattr(term, "target_names", None) or getattr(term, "_joint_names")
                tg = robot.data.default_joint_pos.clone()
                for k, n in enumerate(REAL):
                    if n is not None:
                        tg[:, names.index(n)] = r["tgt"][k]
                ids = [names.index(n) for n in jn]
                raw = (tg[:, ids] - robot.data.default_joint_pos[:, ids])
                env.action_manager._action[:] = raw; env.action_manager._prev_action[:] = raw
                term._raw_actions[:] = raw if hasattr(term, "_raw_actions") else None
            obs = w.get_observations()
            g0 = robot.data.projected_gravity_b[0].tolist()
            last_down = torch.zeros(N, device=dev); still = torch.zeros(N, device=dev); prev = None
            errs = []
            _J = [k for k, n in enumerate(names) if __import__("re").match(r"^(left|right)_(hip_yaw|hip_roll|hip_pitch|knee|ankle)$|^(neck_pitch|head_pitch|head_yaw|head_roll)$", n)]
            _frz = env.action_manager._action.clone() if __import__("os").environ.get("FREEZE") else None
            _ym = []
            if __import__("os").environ.get("YANKE"):
                import mjlab_microduck.tasks.microduck_hd1910_velstand_env_cfg as _V
                _V.yanke_teacher(env)
            for s in range(steps):
                _a = pol(obs) if _frz is None else _frz
                if __import__("os").environ.get("YPOL"):
                    _o = env.obs_buf["actor"].clone(); _o[:, 6:20] += env._yanke_shift; _o[:, 34:48] += env._yanke_shift; _o[:, 51:61] = 0
                    _a = env._yanke_home + env._yanke_teacher(_o) - env._yanke_ours_home
                if _ym is not None and hasattr(env, "_yanke_teacher"):
                    _o = env.obs_buf["actor"].clone(); _o[:, 6:20] += env._yanke_shift; _o[:, 34:48] += env._yanke_shift; _o[:, 51:61] = 0
                    _d = -robot.data.projected_gravity_b[:, 2] < 0.5
                    if _d.any():
                        _ym.append(((env._yanke_ours_home + _a) - (env._yanke_home + env._yanke_teacher(_o))).abs().mean(1)[_d])
                obs, *_ = w.step(_a)
                if _frz is not None and s in (0, 25, 50, 150, steps - 1):
                    G = robot.data.projected_gravity_b.mean(0).tolist(); print(f"    frozen step {s}: g {[round(x, 2) for x in G]} z {robot.data.root_link_pos_w[:, 2].mean():.3f}", flush=True)
                up = (-robot.data.projected_gravity_b[:, 2] > 0.866) & (robot.data.root_link_pos_w[:, 2] > 0.09)
                last_down[~up] = s + 1
                jp = robot.data.joint_pos
                if prev is not None:
                    still += ((jp - prev).abs().amax(1) < math.radians(0.5)) & ~up
                prev = jp.clone()
                if s % 5 == 0 and (~up).any():
                    errs.append(((robot.data.joint_pos_target - jp)[:, _J].abs()[~up]).flatten())
            up_end = last_down < steps; t = last_down * env.step_dt
            by = " ".join(f"{100 * (up_end & (t <= k)).float().mean():.0f}" for k in (1, 2, 4, 8))
            med = t[up_end].median().item() if up_end.any() else float("nan")
            out.append(f"t={at:.1f} g_real {[round(x, 2) for x in r['g']]} g_sim {[round(x, 2) for x in g0]}: %up@1/2/4/8s {by} med {med:.2f} frozen-while-down {still.mean() * env.step_dt:.2f}s" + (lambda e: f" |tgt-q| down med {math.degrees(e.median()):.1f} p90 {math.degrees(e.quantile(0.9) if e.numel() < 16_000_000 else e[:16_000_000].quantile(0.9)):.1f} deg" if e.numel() else "")(torch.cat(errs) if errs else torch.zeros(0)) + (f" |tgt-yanke| down med {math.degrees(torch.cat(_ym).median()):.1f} deg" if _ym else ""))
    print(f"REALPOSE {path.split('/')[-2]}/{path.split('/')[-1]}:\n  " + "\n  ".join(out), flush=True)
env.close()
