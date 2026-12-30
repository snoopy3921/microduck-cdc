"""Watch the real duck and the simulated duck side by side in the browser.

  python scripts/twin_view.py [--version v4|v1] [--viewer window|browser] [--duck duck-cb6b] [--delay-steps 16]

Two ducks stand on the floor of one simulation:

- REAL (left) copies the real duck's pose as robotd reports it (~25-50 Hz over
  ssh): joint angles from the servos, tilt from the IMU. It is not simulated.
- SIM (right) copies the real duck too, until the real duck starts its get-up
  skill (robotd policy "stand_test"). From that moment it starts from the real
  duck's pose and runs the same network in the simulator, with our HD-1910
  servo model. When the real skill ends, SIM freezes in its last pose until the
  next get-up, so the two results can be compared.

Simulation is nominal: no randomisation, no observation noise, no pushes, the
battery at 7.8 V, robotd's action scale 0.955 (its voltage-adapted value).
The command latency is fixed with --delay-steps (5 ms physics steps; training
drew it at random, v1: 3-6, v4: 3-16).

Read-only on the robot: it only subscribes to robotd's state.
By default a MuJoCo window opens on this screen. With --viewer browser, open
http://127.0.0.1:8099 instead (or --bind 0.0.0.0 to reach it from a phone; no password).
"""

import argparse
import os
import json
import math
import subprocess
import threading
import time
from dataclasses import asdict
from pathlib import Path

import torch
import viser
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.registry import load_rl_cfg, load_runner_cls
from mjlab.viewer import NativeMujocoViewer, ViserPlayViewer

from mjlab_microduck.tasks.microduck_hd1910_standup_env_cfg import (
    FTSERVO_HD1910_JSON,
    HEAD_JOINTS,
    make_microduck_hd1910_standup_env_cfg,
)

ROOT = Path(__file__).resolve().parents[2]
RUNS = ROOT / "_local/logs/rsl_rl/microduck_hd1910_standup_backlash"
VERSIONS = {
    # network: (task, checkpoint, task factory options)
    "v1": ("Mjlab-StandUp-Flat-Backlash-MicroDuck-HD1910",
           RUNS / "2026-12-16_17-59-10_finetune_v1/model_11749.pt", {}),
    "v4": ("Mjlab-StandUp-Flat-Backlash-MicroDuck-HD1910-Steady-ObsLag",
           RUNS / "2026-12-18_13-58-40_steady_obslag_v4/model_16400.pt",
           {"servo_json": FTSERVO_HD1910_JSON, "steady": True, "obs_lag": True}),
}
# robotd's joint order: 15 joints, the mouth at index 9 (not driven by the network).
REAL_JOINTS = ["left_hip_yaw", "left_hip_roll", "left_hip_pitch", "left_knee", "left_ankle",
               "neck_pitch", "head_pitch", "head_yaw", "head_roll", None,
               "right_hip_yaw", "right_hip_roll", "right_hip_pitch", "right_knee", "right_ankle"]
REAL, SIM = 0, 1
LOG_DIR = ROOT / "_local/twin-runs"
ROBOTD_ACTION_SCALE = 0.955

# Runs on the duck (standard library only): prints robotd's state as JSON lines.
REMOTE = r'''
import json, socket, sys
s = socket.socket(socket.AF_UNIX); s.connect("/run/robotd.sock")
s.sendall((json.dumps({"jsonrpc": "2.0", "id": 1, "method": "robot.subscribe", "params": {"hz": 50}}) + "\n").encode())
for line in s.makefile("rb"):
    m = json.loads(line)
    if m.get("method") != "robot.state":
        continue
    p = m["params"]; sa = p.get("safety") or {}
    print(json.dumps({"t": p.get("t"), "policy": p.get("policy"), "limp": sa.get("limp"),
                      "g": sa.get("gravity"), "q": p.get("joints")}), flush=True)
'''


class RealDuck:
    """Keeps the newest state of the real duck, read over ssh in a thread.

    Connects again by itself when the stream ends (duck powered off, battery
    change, robotd restart), every 3 s until it answers.
    """

    def __init__(self, host: str):
        self.host = host
        self.latest: dict | None = None
        self.received = 0
        self.error = ""
        self._proc: subprocess.Popen | None = None
        self._stop = False
        threading.Thread(target=self._loop, daemon=True).start()

    def _loop(self):
        while not self._stop:
            self._proc = subprocess.Popen(
                ["ssh", "-o", "BatchMode=yes", "-o", "ClearAllForwardings=yes",
                 "-o", "ConnectTimeout=5", "-o", "ServerAliveInterval=2",
                 "-o", "ServerAliveCountMax=2", self.host, "python3", "-I", "-"],
                stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
            )
            # The script goes over stdin: ssh would hand a -c argument to the remote shell.
            self._proc.stdin.write(REMOTE)
            self._proc.stdin.close()
            for line in self._proc.stdout:
                try:
                    self.latest = json.loads(line)
                    self.received += 1
                    self.error = ""
                except json.JSONDecodeError:
                    pass
            self._proc.wait()
            self.latest = None  # no state: show "waiting" instead of an old pose
            self.error = "(no connection, trying again)"
            time.sleep(3)

    def close(self):
        self._stop = True
        if self._proc is not None:
            self._proc.terminate()


def nominal_cfg(options: dict, delay_steps: int):
    """The task's play config with every randomisation switched off."""
    cfg = make_microduck_hd1910_standup_env_cfg(play=True, backlash=True, **options)
    cfg.scene.num_envs = 2
    cfg.scene.env_spacing = 0.5
    for name in ("push_robot", "foot_friction", "encoder_bias", "base_com", "randomize_com",
                 "randomize_head_com", "randomize_armature", "randomize_mass_inertia",
                 "randomize_joint_friction", "randomize_head_load"):
        cfg.events.pop(name, None)
    cfg.curriculum = {}
    cfg.terminations = {}  # a fall must not reset the simulated duck
    cfg.episode_length_s = 1e6
    for name in ("head_pose", "body_pose"):
        cfg.commands[name].ranges = tuple((0.0, 0.0) for _ in cfg.commands[name].ranges)
    actor = cfg.observations["actor"]
    actor.enable_corruption = False
    for name in ("base_ang_vel", "projected_gravity"):
        actor.terms[name].params["max_angle_deg"] = 0.0
    act = cfg.scene.entities["robot"].articulation.actuators[0]
    volts = float(os.environ.get("SIM_VOLTS", "7.8"))  # the recording's battery, set by sim2real_report.py
    act.vin_range = (volts, volts)
    act.vin_drop_gain_range = (0.1, 0.1)
    act.delay_min_lag = act.delay_max_lag = delay_steps
    cfg.actions["joint_pos"].scale = ROBOTD_ACTION_SCALE
    return cfg


def quat_from_gravity(g) -> list[float]:
    """Smallest rotation (w, x, y, z) taking the body-frame gravity g to world (0, 0, -1)."""
    gx, gy, gz = g
    n = math.sqrt(gx * gx + gy * gy + gz * gz) or 1.0
    gx, gy, gz = gx / n, gy / n, gz / n
    # axis = g x (0,0,-1), angle between g and (0,0,-1)
    ax, ay, az = -gy, gx, 0.0
    s = math.sqrt(ax * ax + ay * ay)
    c = -gz
    if s < 1e-6:
        return [1.0, 0.0, 0.0, 0.0] if c > 0 else [0.0, 1.0, 0.0, 0.0]
    half = math.atan2(s, c) / 2
    k = math.sin(half) / s
    return [math.cos(half), ax * k, ay * k, az * k]


class TwinEnv:
    """The env as the viewer sees it; puts the real pose into the worlds after each step."""

    def __init__(self, wrapped: RslRlVecEnvWrapper, real: RealDuck, status):
        self.wrapped, self.real, self.status = wrapped, real, status
        self.lowpass = None  # per-action alpha, as robotd's skill filter; set by main()
        self.prev_action = None
        env = wrapped.unwrapped
        self.robot = env.scene["robot"]
        names = self.robot.joint_names
        self.real_idx = [i for i, n in enumerate(REAL_JOINTS) if n is not None]
        self.sim_joint = torch.tensor([names.index(REAL_JOINTS[i]) for i in self.real_idx],
                                      device=env.device)
        self.mode = "mirror"  # SIM: mirror -> running -> frozen -> mirror ...
        self.frozen_qpos = None
        self.run_started = 0.0
        self.runs = 0
        self.last_stand_test = -1e9
        self.log_dir = LOG_DIR / time.strftime("%Y%m%d-%H%M%S")
        self.log_file = None

    def __getattr__(self, name):
        return getattr(self.wrapped, name)

    def get_observations(self):
        return self.wrapped.get_observations()

    def _write_real_pose(self, env_ids: list[int], state: dict):
        env = self.wrapped.unwrapped
        ids = torch.tensor(env_ids, device=env.device)
        n = len(env_ids)
        data = self.robot.data
        pose = torch.cat([data.root_link_pos_w[ids], data.root_link_quat_w[ids]], dim=-1).clone()
        pose[:, :2] = env.scene.env_origins[ids, :2]
        pose[:, 3:7] = torch.tensor(quat_from_gravity(state["g"]), device=env.device)
        self.robot.write_root_link_pose_to_sim(pose, env_ids=ids)
        vel = torch.zeros(n, 6, device=env.device)
        vel[:, 2] = data.root_link_vel_w[ids, 2]  # let it settle on the floor
        self.robot.write_root_link_velocity_to_sim(vel, env_ids=ids)
        q = data.joint_pos[ids].clone()
        q[:] = 0.0  # backlash joints at zero
        q[:, self.sim_joint] = torch.tensor([state["q"][i] for i in self.real_idx],
                                            device=env.device, dtype=q.dtype)
        self.robot.write_joint_state_to_sim(q, torch.zeros_like(q), env_ids=ids)

    def _start_sim_run(self):
        env = self.wrapped.unwrapped
        ids = torch.tensor([SIM], device=env.device)
        self.robot.reset(ids)  # servo model state and command delay line
        env.action_manager.reset(ids)
        env.observation_manager.reset(ids)
        self.mode, self.run_started, self.runs = "running", time.monotonic(), self.runs + 1
        self.prev_action = None
        self.log_dir.mkdir(parents=True, exist_ok=True)
        if self.log_file is not None:
            self.log_file.close()
        self.log_file = open(self.log_dir / f"run{self.runs:02d}.jsonl", "w")
        print(f"get-up {self.runs}: logging to {self.log_file.name}", flush=True)

    def _log(self, state):
        if self.log_file is None or self.mode == "mirror":
            return
        d = self.robot.data
        env = self.wrapped.unwrapped
        servo_q = d.joint_pos[SIM][self.sim_joint]
        default = d.default_joint_pos[SIM][self.sim_joint]
        action = env.action_manager.action[SIM]
        row = {"t": time.monotonic() - self.run_started, "mode": self.mode,
               "sim": {"g": d.projected_gravity_b[SIM].tolist(),
                       "z": float(d.root_link_pos_w[SIM, 2]),
                       "q": (servo_q + self._backlash(SIM)).tolist(),
                       "tgt": (default + ROBOTD_ACTION_SCALE * action).tolist()}}
        if state is not None:
            row["real"] = {"t": state.get("t"), "policy": state["policy"], "g": state["g"],
                           "q": [state["q"][i] for i in self.real_idx]}
        self.log_file.write(json.dumps(row) + "\n")
        if self.mode == "frozen" and row["t"] > 30:
            self.log_file.close()
            self.log_file = None

    def _backlash(self, world):
        """Gear-play angle of each servo joint (the encoder reads main + play)."""
        names = self.robot.joint_names
        idx = [names.index(f"passive_{REAL_JOINTS[i]}_backlash") if f"passive_{REAL_JOINTS[i]}_backlash" in names
               else None for i in self.real_idx]
        q = self.robot.data.joint_pos[world]
        return torch.stack([q[i] if i is not None else q.new_zeros(()) for i in idx])

    def step(self, actions):
        state = self.real.latest
        now = time.monotonic()
        if state is not None and state["policy"] == "stand_test":
            self.last_stand_test = now
        # The stream skips states now and then: the skill counts as over only after 0.5 s.
        standing_up = now - self.last_stand_test < 0.5
        if self.mode == "mirror" and standing_up:
            self._write_real_pose([SIM], state)  # start from the real pose of this instant
            self._start_sim_run()
        elif self.mode == "running" and not standing_up:
            self.mode = "frozen"
            self.frozen_qpos = self.wrapped.unwrapped.sim.data.qpos[SIM].clone()
        elif self.mode == "frozen" and standing_up:
            self._write_real_pose([SIM], state)
            self._start_sim_run()

        if self.lowpass is not None and self.mode == "running":
            # robotd: target = alpha * new + (1 - alpha) * previous. Target is
            # default + scale * action, so filtering the action is the same.
            sim = actions[SIM].clone()
            if self.prev_action is not None:
                sim = self.lowpass * sim + (1.0 - self.lowpass) * self.prev_action
            self.prev_action = sim
            actions = actions.clone()
            actions[SIM] = sim
        result = self.wrapped.step(actions)

        if state is not None:
            self._write_real_pose([REAL] if self.mode != "mirror" else [REAL, SIM], state)
        if self.mode == "frozen":
            env = self.wrapped.unwrapped
            env.sim.data.qpos[SIM] = self.frozen_qpos
            env.sim.data.qvel[SIM] = 0.0
        self._log(state)
        self.status(self)
        return result


REAL_RGBA = (0.25, 0.55, 1.0, 1.0)
SIM_RGBA = (1.0, 0.55, 0.15, 1.0)


class TintedViewer(NativeMujocoViewer):
    """Draws REAL blue and SIM orange: both worlds share one model, so the
    duck's colour is set each time the viewer switches to a world."""

    def _sync_model_fields(self, sim, env_idx: int) -> None:
        super()._sync_model_fields(sim, env_idx)
        m = self.mjm
        if m is None:
            return
        duck = m.geom_bodyid != 0
        m.geom_matid[duck] = -1
        m.geom_rgba[duck] = REAL_RGBA if env_idx == REAL else SIM_RGBA


def tilt_deg(g) -> float:
    return math.degrees(math.acos(max(-1.0, min(1.0, -g[2]))))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--version", choices=sorted(VERSIONS), default="v4")
    parser.add_argument("--duck", default="duck-cb6b")
    parser.add_argument("--viewer", choices=("window", "browser"), default="window",
                        help="window: a MuJoCo window on this screen; browser: a page at --bind:--port")
    parser.add_argument("--bind", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8099)
    parser.add_argument("--head-lowpass", type=float, default=0.3,
                        help="robotd's stand_test head filter (config/robotd.toml); 1 = off")
    parser.add_argument("--legs-lowpass", type=float, default=0.7)
    parser.add_argument("--delay-steps", type=int, default=16,
                        help="command latency in 5 ms physics steps (16 = 80 ms: the value at which "
                             "sim fell after standing like the real duck, sim_vs_real.py 2026-12-22)")
    args = parser.parse_args()

    task, checkpoint, options = VERSIONS[args.version]
    env = ManagerBasedRlEnv(nominal_cfg(options, args.delay_steps), device="cuda:0")
    agent = load_rl_cfg(task)
    wrapped = RslRlVecEnvWrapper(env, clip_actions=agent.clip_actions)
    runner = load_runner_cls(task)(wrapped, asdict(agent), device="cuda:0")
    runner.load(str(checkpoint), load_cfg={"actor": True}, strict=True, map_location="cuda:0")
    policy = runner.get_inference_policy(device="cuda:0")

    real = RealDuck(args.duck)
    info = None
    if args.viewer == "browser":
        server = viser.ViserServer(host=args.bind, port=args.port, label="duck: real vs sim")
        origins = env.scene.env_origins.cpu().tolist()
        for idx, text in ((REAL, "REAL (vịt thật)"), (SIM, "SIM")):
            server.scene.add_label(f"/label_{idx}", text,
                                   position=(origins[idx][0], origins[idx][1], 0.35))
        info = server.gui.add_markdown("waiting for the duck...")
    last = [0.0, 0.0]

    def status(twin: TwinEnv):
        if time.monotonic() - last[0] < 0.2:
            return
        last[0] = time.monotonic()
        s = real.latest
        g_sim = twin.robot.data.projected_gravity_b[SIM].tolist()
        lines = [f"**{args.version}**, latency {args.delay_steps * 5} ms, {real.received} states read"]
        if s is None:
            lines.append(f"no state from {args.duck} yet {real.error}")
        else:
            lines.append(f"REAL: policy `{s['policy']}`, limp {s['limp']}, tilt {tilt_deg(s['g']):.0f}°")
        run = ""
        if twin.mode == "running":
            run = f", running {time.monotonic() - twin.run_started:.1f} s"
        lines.append(f"SIM: {twin.mode}{run}, tilt {tilt_deg(g_sim):.0f}°, get-ups {twin.runs}")
        if info is not None:
            info.content = "  \n".join(lines)
        if time.monotonic() - last[1] > 5.0:
            last[1] = time.monotonic()
            print(" | ".join(lines), flush=True)

    # The command sliders reject this task's near-zero ranges, and commands stay at zero anyway.
    env.command_manager.create_gui = lambda *a, **kw: None
    twin = TwinEnv(wrapped, real, status)
    alpha = torch.full((14,), args.legs_lowpass, device=env.device)
    alpha[list(HEAD_JOINTS)] = args.head_lowpass
    twin.lowpass = alpha
    if args.viewer == "window":
        # Both ducks in one window: REAL is world 0 (left), SIM world 1.
        viewer = TintedViewer(twin, policy)
        viewer._show_all_envs = True
        print("REAL = left duck, blue; SIM = right duck, orange; status lines below every 5 s", flush=True)
    else:
        viewer = ViserPlayViewer(twin, policy, viser_server=server)
        original_setup = viewer.setup

        def setup():
            original_setup()
            viewer._scene.show_all_envs = True

        viewer.setup = setup
        print(f"Open http://{args.bind}:{args.port}", flush=True)
    try:
        viewer.run()
    finally:
        real.close()
        env.close()


if __name__ == "__main__":
    main()
