---
name: velstand-hd1910-run
description: "2026-12-23 one-network walk+stand+getup training on the 5080 (both GPUs, user OK'd GPU 0) from getup v1; why runs forgot the get-up and the fixes (reward gate, critic warm-up)"
metadata:
  node_type: memory
  type: project
  originSessionId: acfccd93-9d5d-4182-b71f-7e9acf8a8699
  modified: 2026-12-23T16:53:11.179Z
---

User wants one policy for get-up, stand and walk ("làm kiểu một cái làm hết đi, từ cái getup rồi train tiếp"), trained on the 5080. User OK'd using both GPUs ("Cả GPU 0 và 1") although GPU 0 also holds user buupq's Isaac Sim.

Sim-vs-real findings (real get-up 2026-12-23, microduck-cdc-train/_local/getup/twin_rec_2.jsonl):
- Real servo targets replayed open-loop in sim (luwu HD-1910 fit) match real joints within ~5° RMS: servo model is fine.
- twin_view.py on the laptop runs sim at ~28 steps/s, not 50: don't judge speed from it; use sim_vs_real.py offline.
- Real shakes ~5 Hz once upright; sim matches only with 40 ms command lag + obs lag (hence steady/obs_lag on).

Task Mjlab-VelStand-Flat-Backlash-MicroDuck-HD1910 (training/src/.../microduck_hd1910_velstand_env_cfg.py). Actor-only init from logs/rsl_rl/microduck_hd1910_velstand/getup_v1/model_11749.pt (decided from the checkpoint file: critic mismatch). 5080 dir /mnt/hdd/users/huynng2/microduck-cdc, launcher _local/run_standup.sh with TASK=..., `--gpu-ids all`, logs _local/<run>.log. Kill a run by its process group (setsid).

Why runs lost the get-up (all fixed in code 2026-12-23 ~23:50):
1. velstand_v1init (stock schedule): get-up practised too late. Fix: early_getup (prone starts + bounty from iter 0).
2. velstand_early_2gpu: v1 still got up 84% in this env at iter 0, but forgot by iter ~50. Lying still earned more than getting up (5 s from the ground: lying 25.9 vs rising 18.6), because velocity/head/pose tracking were ungated. Fix: upright_gated wrapper on track_lin/ang, head_pose_tracking, pose, head_action_rate, target_beyond_range (lying now −0.07, rising +18.9).
3. velstand_gated_2gpu still forgot by iter ~48. Suspect: the new critic's wrong advantages early on. Fix: MicroduckOnPolicyRunner freezes the actor for MICRODUCK_CRITIC_WARMUP=150 iterations after an actor-only load.
velstand_warm_2gpu kept the get-up (iter 250 and 1250: 100% from every pose in eval_standup; recovery_success drops in the log only because it gets up in <0.5 s). It did not walk yet by 1250 (air_time ~0.09).
2026-12-24 ~01:15: stopped at 2288; current run velstand_push_2gpu = full resume from warm model_2250 with harder pushes (PUSH_VELOCITY_RANGE x±0.5 y±0.4 roll±1 pitch±1.5 rad/s, every 2-5 s), to iter 6250. Its iter 3000 went on the duck 01:40 (behavior/walk-cdc-push3000): caught every push incl. one to +59°; the +66..+100° stretches were the user LIFTING the duck, not falls (user corrected me: don't read pitch >60 as a fall without asking).
2026-12-24 ~02:00: user wants Feetech's own HD-1910 fit (ftservo_hd1910_m6.json), not LuwuDynamics' 1910_m6: velstand cfg now defaults servo_json to FTSERVO_HD1910_JSON. Run velstand_ft_2gpu = full resume from push model_3250, to 6250. In sim, standing with either servo model is dead still, so the model choice does not explain the real 4.5 Hz sway; the 75-120 s 'quiet' real stretch had joint vel rms ~50°/s and yaw rate 42°/s, so it was not quiet standing. Need a hands-off standing recording. Later (onenet_1.jsonl, 02:55) hands-off standing was dead still (gyro <0.5°/s), i.e. matches sim.
2026-12-24 02:55: stand_test button now runs the same one network as walk (push3000), unfiltered; getup v1 gone (user: "dùng model mới luôn"). Real face-down get-up 0.46-0.52 s, face-up 2.6 s (rolls over first).
User's target for 2026-12-24: several models to try; stands steady, survives random pushes on head and trunk, gets up from every pose (face-up weak). eval_push.py (scratchpad) on push3000: 0.2 s head push 2 N backwards -> 98% fall, trunk 3 N back -> 83%; backwards is weakest.
02:55 runs (from ft_2gpu model_3750, Feetech servo): velstand_hand (GPU 0, task ...-HD1910, random hand pushes on jaw_soft 0.5-3 N and trunk_base 0.5-5 N, 0.05-0.4 s, every 1.5-5 s) and velstand_hand_faceup (GPU 1, task ...-HD1910-FaceUp: same + prone 0.45 with face_down 0.25, crouch 0.1), 2500 iters each.

On the duck since 2026-12-24 00:45: walk slot = behavior/walk-cdc-warm1250 (warm iter 1250), limp_fall OFF (user: "tắt cmn limp_fall đi"; it went limp at ~26° tilt and stole recoveries). User: stands steady, can't catch strong backward pushes, face-up get-up hard in real.
Sim vs real standing (warm1250): posture matches within ~2°, but real sways ~4.5 Hz (gyro rms ~20°/s, chatter 1.1°/step) while sim stands dead still even with 60 ms lag + obs lag + noise; real joints barely move for small target changes (stiction/deadband) and knees sit 6-7° off target. Not modelled yet.
Before: walk slot = behavior/walk-cdc (velstand_v1init iter 2500, no get-up; stand_test v1 still gets it up). User: walks OK, not harsh. P5/D0. Servo 30 zero_raw 2000→2034 (head forward ~4.7°), still fell backward in 2 stints, too little data. Servo 30 measured not weak.

**How to apply:** download a checkpoint, run scripts/eval_standup.py and the scratchpad probes (probe_velstand.py, probe_rewards.py) before packaging with pack_walk.py. See [[training-elsewhere]], [[hd1910-models-only]], [[servo-p5-d10]].

2026-12-24 midday: runs velstand_hand / velstand_hand_faceup (from ft 3750) finished 6249. Sim: front/side pushes far better, back pushes no better (no policy steps: air time 0.13 s). On the real duck hand 6249 kept the neck down after get-up (target -56..-81°; sim same get-up lifts to +17), hand_faceup 6249 the same — user went back to push 3000 (live, release 20261224-125040). Then user: "neck must be high" + "step back and forth": tasks ...-HD1910-Step and -Step-FaceUp (neck_low charge, 40% resets with neck lowered, track std 0.32→0.18 weight 3, 70% of hand pushes front/back), runs velstand_step (GPU0) and velstand_step_faceup (GPU1) from push_2gpu model_3000, 3000 iters, done ~15:00. Hip-roll zeros narrowed 5° each (user): left 2035→2092, right 2103→2046 (installed directly to /etc, robotd restarted).
2026-12-24 13:50: user: keep the Feetech servo model, no more luwu ("we found the sim2real match"). Evidence: real neck stalls at -54° under target -42° after get-up; open-loop replay with Feetech gives -56°, luwu lifts to -41°. All Feetech-trained models so far (hand 6249, hand_faceup 6249 and 5000) kept the head down on the real duck; the Step runs' neck_low charge + lowered-neck resets are the fix being tried. sim2real_report sims now use the Feetech model (sim_walk default is luwu).
2026-12-24 afternoon: step 5000 on the real duck: split stance (feet ~4 cm apart front/back, same in sim) and threw itself down while standing (neck -120 get-up move, 4 falls in 107 s) — likely recovery_success bounty exploit; don't reuse the Step recipe (70% front/back pushes + track std 0.18). ft 3750 (push 3000 recipe + Feetech, never hand pushes) was fine on the real duck: symmetric, neck +12, face-down 0.42 s, face-up 3.8 s. User then went back to push 3000 (live, release 20261224-144043). Hip narrowing is not why the hand/step models failed (hand 6249 failed before it). New tasks -Ft / -Ft-Hand = ft recipe + fixed hip-roll encoder offset (left +5°, right -5°, matching the 57-count zero change). Runs velstand_p3k_narrow (GPU0, -Ft) and velstand_p3k_narrow_hand (GPU1, -Ft-Hand) from push_2gpu model_3000, 3000 iters, started ~14:45, ~1.5 h.
2026-12-24 14:40: user confirmed the hip-roll offset direction for training ("đúng hướng r" to: real legs stand 5° further in than the encoder, case A) — keep narrow_hips in the -Ft tasks. Third run velstand_p3k_narrow_neck_faceup (-Ft-NeckUp-FaceUp, GPU1 shared) from push 3000. Tool: training/scripts/render_stand.py draws real vs sim standing pose.
2026-12-24 16:00: p3k_narrow 4500 (trained WITH the +5° hip-roll offset) threw itself down every ~4 s on the real duck (30 falls/130 s) while ft 3750 (no offset) was fine → the offset was wrong; the new hip-roll zeros are taken as true. Offset dropped from all -Ft tasks (narrow_hips flag stays, unused). Duck back on push 3000 (release 20261224-155830). Runs velstand_p3k_ft (GPU0, -Ft), velstand_p3k_ft_hand (GPU1, -Ft-Hand), velstand_p3k_ft_neck_faceup (GPU1, -Ft-NeckUp-FaceUp), all from push_2gpu model_3000, 3000 iters.

2026-12-24 15:45: push3000 (push_2gpu) was trained with luwu 1910_m6.json, NOT Feetech. Every Feetech-trained
continuation (hand, step, p3k_narrow, p3k_ft 3500: 10 falls + 5 neck dives in 180 s) was worse on the real duck than
push3000; only ft 3750 was ok. User: "p3k_ft tệ hơn 3000". So the Feetech neck-stall match does not make a better
training model; luwu is the evidence-backed choice for training. Stock youttiao/kryakva standups also failed on our duck.

2026-12-24 17:00: debugged "our control lags more than other checkpoints": all 15 servos read accel (reg 41) = 0
already (the 64 in feetech.rs is a test fixture); step dead time ~28 ms (kryakva's fit: 25 ms) so servos are not
slower; youttiao with joint_velocity=position_difference still thrashed (neck pinned -90) -> velocity lag not the
cause; config back to default velocity. deploy/servo_step.py got --accel (restores reg 41 after).
Runs launched 17:00 from push_2gpu model_3000, 3000 it, ETA ~19:15: velstand_p3k_lu_faceup (GPU0, luwu, task
-Lu-FaceUp) and velstand_p3k_mix_faceup (GPU1, luwu legs + Feetech neck/head via head_servo_json, task -Mix-FaceUp).

2026-12-24 evening: lu_hand_neck 4250 (81122ef6) live with new robotd (keeps last action at the stand_test->walk
hand-over when both slots hold the same ONNX and filters; release 20261224-183419-fa47a797). User: catches back pushes
well, front pushes splay the legs + squat instead of stepping, sways standing. lu_hand_neck COLLAPSED at ~it 5565
(episode length 1000 -> 460, get-up 0% at 5750/5999; 5500 still 100%): always eval each checkpoint, never trust the
last one. lu_faceup 5999 fine in sim (packaged walk-cdc-lufaceup5999, 20c19e1d). Run velstand_lhn_frontstep (GPU1,
from lu_hand_neck 4250, task -Lu-Hand-FrontStep: feet_splay, neck_low_any, calm_leg_rate, 70% axis pushes).
--rec checks in sim2real_report are only valid for the policy that ran in that recording.

2026-12-24 night: ROOT CAUSE of standing sway = sim command lag too big. Real HD-1910 extra lag ~0-5 ms (servo_step_sim fit),
training used STEADY_DELAY_LAGS (3,16) = 15-80 ms; at 5 ms in sim old policies oscillate (gyro rms 45 deg/s). New tasks
-Lu-FaceUp-LowLag / -Lu-Hand-NeckUp-LowLag (delay_lags=(1,4) = 5-20 ms). lufu_lowlag 7998 (28bc6d5a, behavior/walk-cdc-lufulowlag7998):
get-up 100% all poses every ckpt, 5 ms stand gyro 1.4 deg/s; live 22:30 in walk + stand_test (release 20261224-232810-fa47a797).
luhn_lowlag 6249 exported too (_local/export/luhn_lowlag_6249), not packaged. Future runs should use low lag.
CORRECTION 22:40: lufu_lowlag 7998 FAILED on the real duck: got up from face-down, then leg targets chattered 14 deg/step
(5999: 7 deg/step, |tgt-q| 21 vs 10 deg) and it flipped over backwards twice (_local/getup/lfl7998_1.jsonl). Reverted to
lu_faceup 5999 (release 20261224-233132-fa47a797). So low lag alone is wrong: the big training lag was covering for
something real (likely slow large-step servo response, 90% at 180-410 ms) that the luwu model does not reproduce.
23:00: in-air step test re-read: real HD-1910 peak speed = luwu (~140 deg/s), real ~10 ms behind luwu and stalls ~1.5 deg
short of goal (rise-time gap was a 90 % threshold artifact). Real quiet-standing gyro (4.2) sits between sim at 5 ms (13.6)
and 15 ms (1.4) -> effective lag ~10 ms. Pipeline verified (real_obs_check corr 1.000). Launched velstand_lufu_midlag
(GPU1, -Lu-FaceUp-MidLag, delay_lags (2,10) = 10-50 ms, from lu_faceup 5999, 2000 it).
00:30 12-25: lufu_midlag done. Pick 6750 (d28426e4, behavior/walk-cdc-lufumidlag6750): get-up 100% all poses (7000+ tumbled 90-94%),
sim stand calm at 5/10/15 ms (5999 falls into 48 deg/s oscillation at 10 ms), pushes at 10 ms + luwu (eval_push --lags 2 2 --luwu)
slightly better than 5999 (trunk back 4N 40% vs 48%). 7998 (993b458e) packaged too, weaker on back pushes. Not yet on the duck
(duck offline at 23:45).
02:10 12-25: legs_lowpass != trained filter is REFUSED by robotd ("target filter differs from training", deployment.rs ~496):
policy unavailable -> on-robot.sh health check failed -> go_back() to stock commissioning robotd + factory calibration.
Recovery: systemctl stop robotd (guard wants policy_enabled False), then install.sh again (restores our calibration). A smoother
policy needs training (action-rate penalty), not a runtime filter. 6750 unfiltered live again (release 20261225-021354-fa47a797).
02:30 12-25: user asked push 3000 back on the duck (live, release 20261225-021904-fa47a797). Then "train đi": velstand_midlag_calm
(GPU1, -Lu-FaceUp-MidLag-Calm: leg_action_rate = upright_gated joint_action_rate_l2 on legs, weight -1.0, from midlag 6750,
1500 it). Stock replica walk contract (1cbf8730) is also trained unfiltered (1.0/1.0); 0.5/0.7 is robotd's default for legacy nets.
03:25 12-25: midlag_calm 8249 (0c8a49fb, behavior/walk-cdc-midlagcalm8249) live in walk + stand_test (release 20261225-032306-fa47a797).
Sim: get-up 100% every ckpt; kick leg jumps back 12 / front 24 deg (6750: 33/42, push3000: 12/35); BUT standing at 10 ms
fell into 40-50 deg/s oscillation in 1 of 3 runs (6750 0/3). push3000 on rubber floor 12-25: quiet gyro 0.9 deg/s, no falls.
USER VERDICT 03:40 12-25: calm 8249 "ngon", ok on both rubber and tile floors; the 2 falls in calm8249_2.jsonl were hard pushes
(it got up by itself). Real quiet standing gyro 0.4 deg/s, leg jump 0.2 deg (push3000 0.9/0.6, 6750 3.1/1.9). Current best.
Recipe that worked: luwu servo, 10-50 ms command lag, face-up starts, upright-gated leg action-rate -1.0.
03:50 12-25: user: deliver by 12-25 day (1) face-up get-up, (2) velocity-tracking walk; skills (separate nets) only if time.
Calm 8249 does NOT walk in sim (0.2 m/s cmd -> 0): tracking std sqrt(0.1) let standing earn 67 %. Runs from calm 8249:
GPU0 velstand_calm_walk (-MidLag-Walk: track std 0.15/0.4, weight 3, leg rate only on stand-still cmd);
GPU1 velstand_calm_back (-MidLag-Back: face-up roll spawns +-90 deg, 50 % random-joint lying starts, roll_progress x5).
Research (Pollen velstand v8, Yanke01, Luwu xgoduck_rl, HoST/HumanUP): all microducks get up from the back by rolling to
the belly; real calm 8249 face-up: 7/7 up but 0.6-9.3 s (sim 0.44 s). Watcher: scratchpad/watch2.sh.
05:10 12-25 results: calm_walk (std 0.15/0.4) walked forward only (~0.25 m/s), never turned/sideways, sometimes walked at cmd 0.
Cause: mjlab track_angular_velocity also charges trunk roll/pitch rate (xy ang vel); std 0.4 + ~50 deg/s gait wobble -> ~1 %.
Fix = _walk_focus_v2: yaw_rate_tracking (z only) std 0.5, lin std 0.2. Runs from calm_walk 10248 (2026-12-25_02-38-38):
GPU0 velstand_walk2 (-MidLag-Walk2), GPU1 velstand_walk2back (-MidLag-Walk2Back, + back_getup). Watcher scratchpad/watch3.sh.
sim_walk validated: Yanke01 walk tracks fwd/side/yaw in our sim. calm_back: no sim difference vs 8249.
Face-up gap: eval_standup.py uses the old StandUp env (not luwu/lags) -> use NEW scripts/eval_faceup.py (velstand env,
plain/rolled/random-joint back starts) and scripts/eval_fallback.py (pushed onto the back). Sim 8249: ~100 % up, 0.5 s
(fallback 1.2 s); real 3-9 s, rocking ~1.3 s cycles: crunch tips trunk past 90 to 125-170 deg (over the head) and back.
Real limp rest on back = 90-91 deg = sim. Hip roll stops +-22 deg real = sim limits. Real joint speeds ~500 deg/s p95.
Not reproduced in sim yet -> compare face-up candidates on the real duck.
04:35 12-25: walk2 (yaw-only reward) still ONE forward gait ~0.28 m/s for any nonzero command (lateral/yaw cmds -> walks
forward) in sim_walk; eval_track (new, training env, 64 envs) agrees: no lateral, no turn in place. Stopped walk2 at ~11300.
Our lineage started from the stand-up net (getup_v1) and never learned to walk. Yanke01 ONNX has the same MLP
(61-512-256-128-14 ELU, baked normalizer) -> converted to actor-only ckpt _local/logs/.../yanke_init/model_0.pt (std 0.2).
In our env Yanke01 tracks all directions (yaw 0.71/0.8, lateral 0.17/0.2) but falls 25-83 % (wobble 110-160 deg/s) and
face-up is slow (5.5 s). Run velstand_yanke_ft (GPU0, -Walk2Back, actor-only init + 150-it critic warm-up, fresh curriculum,
3000 it). Watcher scratchpad/watch4.sh (eval_track + eval_faceup).
Skills: sim_skill.py (new) on our duck: stock ground_pick/roulade/kick_left/kick_right all fine in sim (kick_left's real
fall is not the net); HF youttiao ground_pick + expressive-excited fine, spin falls. Packaged behavior/skill-hf-groundpick,
behavior/skill-hf-excited from the stock ground_pick sidecars (validate-policy OK with local target/debug/robotd +
ORT_DYLIB_PATH to the venv's libonnxruntime). Phase skills share the ground_pick slot (period is robotd-wide).
07:10 12-25: yanke_ft done (2999): eval_track all directions, 0 % falls, standing wobble 8-13 (= calm), face-up ~100 % 0.5 s,
pushed-onto-back up faster than 8249 (med 1.0 vs 1.2-1.3 s). Packaged behavior/walk-cdc-yankeft2999 (sha 75353310, HOME = 8249,
validate OK). BUT new scripts/eval_start.py (3 s calm stand, then command): from rest it only reliably starts on fwd 0.2;
0.1 fwd / sideways / turn-only leave 30-95 % standing still (8249: ~never walks). Cause: mjlab samples all 3 axes together,
stand->walk change rare, std 0.2 pays 78 % for standing at 0.1. Fix walk_v3 (task -Walk3Back: mixed_twist interval event
1.5-4 s, 30 % stand / 45 % single axis / 25 % mix; lin std 0.12, yaw 0.35); runs velstand_walk3 (GPU0, from yanke_ft 2999)
and velstand_walk3b (GPU1, from yanke_ft2 2999), full resume, 1500 it, watcher scratchpad/watch5.sh (adds eval_start).
sim_walk.py: now forces obs twist each step; it uses the stock velstand cfg + action scale 0.955 + filter unless
--no-filter, so for our unfiltered scale-1 packages it is only a rough check; prefer eval_track/eval_start.
10:05 12-25: walk3 (v3: std 0.12/0.35 + mix every 1.5-4 s, 30 % stand) made it stand still more (0.12 m/s at 0.2, no turn);
walk3p (+hand pushes) took pushes like 8249 but barely walked. walk4 (v2 stds + mix 3-8 s, 10 % stand) from yanke_ft 2999:
4250 best start-from-rest (fwd .2 100 %, .1 84 %, back 66 %, turn 88/83 %; sideways ~0 everywhere), tracking like 2999,
push like 2999 (head front 3N 71 % fell vs 8249 5 %). walk4p (+hand pushes): pushes better only as walking fades.
Trade-off walk vs push not solved. Packaged behavior/walk-cdc-walk4-4250 (sha 2df12f78, HOME = 8249, validate OK).
Idea offered: walk slot = walk4 4250, stand_test = 8249 (user picks). Duck offline at 10:05.
14:15 12-25: walk4 4250 installed in walk slot (release 20261225-141438), stand_test still 8249 for its 5 s. User: walk "ngon",
forward wobbles, can't combine turn with fwd/back; face-up "can't roll" (a small push and it rolls + stands).
15:10: FACE-UP GAP FOUND: sim trunk collision was only battery+support (|y|<27 mm); shells (|y|~45 mm) visual only.
cdc_duck_profile.add_shell_collisions (named *_shell_collision, condim 3) now DEFAULT ON in the velstand builder
(shell_collision=True). With shells, sim walk4 lies still from the real stuck poses (scripts/eval_realpose.py: 9-16 % up,
was 100 %) = real. Real fallen poses mostly g_z>0 (over the head) + rolled; old back starts only g=[-1,0,0].
data/real_fallen_poses.npz (1457 real (g,q) samples) + real_pose_init reset (25 %). Run velstand_walk5 (GPU1, -Walk5Back,
from walk4 4250, 2000 it); watcher watch6.sh adds REALPOSE.
Kicks on real: stock kick_right's outputs explode (targets -5500 deg within 0.5 s); stock kick_left cut at 0.5 s mid-motion
-> walk4 flails hips +-60-80 deg -> thrown back. Sim eval_handoff.py (new) doesn't reproduce (4 % fall).
User: "train our own, no workaround" -> tasks/microduck_hd1910_skills_env_cfg.py: our duck (backlash, luwu, lags 10-50 ms,
shells) on BallKick L/R, GroundPick, Roulade, SitStand (task ids ...-HD1910-Ours[-Left/-Right]); init from stock HD-1910
ONNX via scripts/onnx_to_actor.py (_local/skill_init/<exp>/stock_init/model_0.pt, also on 5080). kick_left/right running
GPU0 (2048 envs each, 1500 it). Watcher scratchpad/watch_skill.sh (export + eval_handoff). Plan: robotd kick duration
~2 s so the kick settles before the walk takes over.

**2026-12-25, 15:20–17:50** (laptop time)
- **walk5 5500 is in the walk slot.** On the real duck it still froze face-up. The neck reached its target; the policy never asked it to swing back.
  - Standing still with a zero command it rocks at about 35 °/s, 1.7 Hz. walk4 did the same. 8249 rocks at 8 °/s.
  - In sim, adding lag makes walk5 and 8249 behave alike, so lag doesn't explain the difference.
- **Our kick v2** (left 2498, right 1750; sim showed 2 % falls) fell on all 3 real tries. The trunk pitched back from about 0.4 s.
  - Feeding the real observations back into the network reproduced the real targets exactly, so the robotd path is fine.
  - Back to the stock kicks (0.5 s) at 17:46.
  - Kick v3 is training: started from stock, fixed learning rate 1e-4, no target-range penalty, a checkpoint every 50 iterations.
- **Our hop 2250** went into the `hop_stable` slot at 17:51 (1.5 s, command 0, button in the web page), at the user's request.
  - I had warned that the kick sim result didn't transfer.
- Packaging script: `training/scripts/pack_skill.py`.

**2026-12-25, 18:00–18:35** (laptop time)
- **Our hop 2250 on the real duck** never lifted off. The legs thrashed ±80° every 50–100 ms and the duck flipped over backward.
- **Replay of the real targets in sim** (scratchpad replay_tgt.py):
  - Sim joints track no faster than the real ones.
  - The sim trunk pitched forward where the real one pitched back.
  - User: "trọng tâm lệch tí ko sao" (a slight centre-of-mass offset is fine).
- **Happy hop from Pollen's policy, on our setup:**
  - Started from Pollen's joanfox/microduck-happy-hop (XL330, tested on a real duck), stored in `_local/pollen_happy_hop`. The user asked for this explicitly.
  - Run as-is on our duck it falls 79 % of the time in sim.
  - Fine-tune task: `Mjlab-HappyHop-Flat-Backlash-MicroDuck-HD1910-Ours`, experiment `hd1910_happyhop`, run `happyhop`. Launched at 18:31 on 5080 GPU0, 3000 iterations.
  - Rewards follow their model card: bilateral foot clearance 30/35 mm, landing above 20 N costs, one hop, settle at HOME by 2 s, 3 s episode.
  - Watcher: scratchpad `watch_happyhop.sh` (hand-over to walk5).

## 12-25 evening (laptop ~18:00-18:40)
- Real face-up stuck = walk5/walk6 hold neck -30 and stop. Getup v1 (behavior/getup, 6b12ce1a) rolled the real duck from the same pose on 12-23 (getup_handover_1/2): neck +50 back, then whip forward with targets -119..-164 deg (past range) + head +72 + hip kick. User: v1 flips but servos harsh; NOT to be put back in robotd ("ko đưa getupv1 lại"), use it as teacher only.
- walk7 = Walk6Back + getup_teacher (v1 ONNX as teacher while trunk tilt >60, weight 3, std 0.5) + real_pose prob 0.5; task ...-MidLag-Walk7Teach, run velstand_walk7 on GPU1 from walk6 7499, 2500 it.
- Kick v3 799 L/R installed (d3a92575 / 2a277b5e); fell 3/3: kick targets up to 3185 deg, walk takes over with that last action and throws legs. User keeps v3 live until v4. Cause: kick trained in 5 s episodes, robotd window 0.5 s.
- Kick v4 (microduck_hd1910_kick4_env_cfg): 0.6 s episodes, range penalty on, end (t>=0.4) rewards HOME legs / still / small action; from stock_init, lr 1e-4 fixed, 1000 it, GPU0 runs kick4_left/right.
- 12-25 ~20:00 (laptop): walk7 9998 (5c271892) installed in walk + stand_test, kick4 999 L/R (86ad0a96 / ee998bfd) in kicks, all UNSCORED at the user's word ("kéo về cho lên luôn đi, khỏi chấm"); the user tests and reports. Neck zero back at 2263.
- Running: walk8 (Walk8 task: walk7 + neck servo fit ftservo armature x4 + neck_high 24 deg standing) on GPU1 from walk7 9998; happyhop2 (fixed clearance baseline bug: ankles stand at 33 mm, not 25) on GPU0 from pollen_init.

2026-12-25 late: walk8 12497 live (walk + stand_test) — still stuck face-up/side on the real duck. Cause found: real
duck rests still at back-side pose (g ≈ [-0.83,0.55,0.09]) and the policy's output is a fixed point there (ONNX on the
recorded obs = the real targets); in sim the same pose rolls to the side in 0.5 s, so sim never needed the whip.
Fix = "cradle" event (torque holds trunk where it settles on its back, cap 0.1–0.45 N·m, p 0.7); with cradle 0.3
walk8 in sim is stuck 75 % like real. walk9 = walk8 + leg friction ×0.8–1.6 / play ×1–2.5 + leg motion cost at zero
command (standing wobble). walk10 = walk9 + cradle, GPU0 from walk9 13750. Eval tool: training/scripts/eval_realpose.py
with CRADLE=0.3 Z0=0.06 SEED_ACTION=1 (old default dropped from 30 cm). User: head decides the flip, legs are fine.

2026-12-26 02:15: user set the walk5-11 line aside ("quay về walk4"): duck = walk4 2df12f78 in walk + stand_test, P5/D0.
P7 test had flipped at once. Cause found: lying down our targets sit 1-4 deg from the joints (median), Pollen/HF/stock
13-43 deg, so at P5 our servos barely push; real HD-1910 has a load dead band the sim BAM lacks. New branch from walk4
4250: walk4d = servo dead band 1-4 deg in sim (FeetechBamActuator.deadband) + action_rate/torque_rate only upright +
shells + real poses + trunk lock + lying-still cost (GPU0); walk4dlag = same with lag 10-80 ms (GPU1; real target->motion
~60-95 ms from a 26 Hz log). User wants the commands to go farther so P5 reacts strongly; wobble still open.

12-26 03:12 duck time: walk4dlag 6500 (sha cab94155…, walk4 + sim servo dead band 1-4 deg + lag 10-80 ms) live in walk and stand_test at P5/D0. Sim from real stuck pose: 98 % up, |tgt-q| while down median 12-22 deg (walk10 was 1-4). walk4d 6500 packed too (behavior/walk-cdc-walk4d-6500, sha 3980f65f…), not installed.
12-26 03:30 duck time: walk4dlag 6500 on duck = 1/6 face-up up; 5x froze on back-and-side g~[-0.45,0.69,0.57], tgt~q 1 deg (ONNX fixed point). Sim with those targets held rolls onto the side in 0.5 s, so sim never shows the still pose. 03:45 launched walk4e (GPU0) / walk4e2 (GPU1) from walk4dlag 6750, to 9750: trunk lock any down pose (0.9, 1-4 s, re-arm 0.5), still_not_upright -5 (tilt>30), weak_cmd_not_upright (larger half of |tgt-q| < 35 deg, -4; e2: 42 deg, -8), dead band 2-8 (e2: 3-10). User wants 35-42 deg targets while down and "tăng lên tiếp" if still weak.
12-26 12:45 duck time: walk4e2 then walk4e on duck: face-up OK (walk4e2 3/4 up) but standing wobble bad (walk4e2 75 deg/s rms), user: "cả hai bản đều tệ". User then asked for "bản getup gốc" and picked getup v1: v1 (6b12ce1a…) in stand_test for a try, walk slot walk4e 9749 (0d91f359…). This is the user's own call and overrides the earlier "ko đưa getupv1 lại" for now.
12-26 12:50 duck time: walk4f (GPU0, from walk4e 9749) / walk4f2 (GPU1, same task from walk4e2 9749), to 12249: replica walk 1cbf8730 (Pollen velstand 9599, HD-1910, same obs/HOME; stood dead still on the duck, stock_ours_2 median 0.4 deg/s) as teacher while upright + still command (std 0.15, w 4); teacher onnx in training/src/mjlab_microduck/tasks/data/replica_walk_9599_policy.onnx. User asked "pollen đứng sao ko train theo nó". Standing-wobble medians from recordings: stock replica 0.4, yanke01 0.5, walk4 0.4, ours since walk5 28-45.
12-26 14:40 duck time: user: walk5 is our best (now on duck in walk+stand_test, one model). Found Pollen replica (and by our sim, Pollen itself shakes in our sim: sim does not model standing). walk5 vs Pollen config: action_rate -0.1 vs -1.0 upright, no servo_acc_spike/servo_stall, standing ramped 2->25 % vs 25 %, bigger DR (push 0.5+rot, friction 0.5-2.5, encoder bias +-0.05 vs +-0.015). Stopped walk4f/walk4g; launched walk5p (GPU0, Walk5P = Walk5Back + pollen_like) and walk5pl (GPU1, + delay 15-30 ms) from walk5 5500 to 8500. User OK'd encoder bias +-0.015 (zeros good enough: Pollen/Yanke stand still on them).
12-26 14:55 duck time: user: encoder bias 1.5 deg, no 15-30 ms variant, train on 2 GPUs. Run velstand_walk5p_2gpu (Walk5P, bias +-1.5 deg) from walk5 5500, 2000 it x 2 GPUs x 4096 envs, ETA ~1 h. 2-GPU launch: run_standup.sh 0,1 ... --gpu-ids all (a list "--gpu-ids 0 1" is refused by tyro; without it mjlab uses one GPU).
12-26 15:10 duck time: walk5p 6500 (sha ee0cb10f…, behavior/walk-cdc-walk5p-6500) live in walk + stand_test. User: "ko lắc nhé, ngon lắm" — first of ours to stand without shaking since walk4. The fix was Pollen's smoothness setup (action rate -1 upright, servo spike/stall costs, 25 % standing, milder DR), not more sim tricks. Keep these settings in every future run. Recording walk5p6500_1.jsonl.
12-26 15:20 duck time: walk5p on duck walks with neck whips (neck cmd -81..35 deg, sd 22; sim sd 1.8); fell back twice. User likes our backward walk (keep it), wants head a bit higher and head shaking charged while moving; thinks the whip is the push reflex. walk5q (Walk5Q = Walk5P + head_up reward neck HOME+5 deg w 2 + head_shake_moving -0.1 on head joint vel^2 while moving) chained on 5080 (_local/chain_walk5q.sh) to start from walk5p's last checkpoint when it exits, 1500 it on 2 GPUs.

12-26 afternoon face-up flip study: scripted right-leg strike/swing (CEM in sim) and Yanke01's flip replay did not flip the real duck; it rolled across the back to the other side instead. User's hand flip (hand_flip_1): moment leg hip yaw +20 -> -45..-84 and hip pitch 45 -> 100-130 (both past our limits yaw -30..25, pitch ±90), knee held ~70; support leg only hip roll out +15; head yaw follows. Replayed with servos, hip pitch stalls ~95 and yaw ~-28 on the floor. getup v1 P5/D15 3/7 up from flat back. Proposed next (not yet approved): while not upright, reward sum|tgt-q| 150-250 deg, penalise >300 (brownout), and penalise spin right after reaching upright; train from walk5q.

12-26 16:25 laptop: walk5q stopped at 8250 (8000 on duck: neck 25 deg, no head whip, stands 0.5 deg/s; user happy). walk5y launched (2 GPUs, save every 100) from walk5q 8250: Yanke01 get-up teacher while down (target-space, HOME shift; checked vs robotd <1 deg), ONE speed (user: web at 100 % = fwd/back 0.3 m/s, turn 1.5 rad/s; no sideways, no mix; fixed_twist + fixed_twist_keep), straight_drift -1 (yaw rate /0.3, vy /0.1 while told straight). 5080 GPUs shared with other users' jobs -> 14 s/it. User: our network must get up by itself after a fall (no Yanke in the final); deadline ~19:00 laptop to have it on the duck; monitor checkpoints, analyze and fix if bad. Web Move tab slider removed (studio/web/move.js, speed fixed 1) — deploy with deploy/studio.sh install when the duck is up. Eval script scratchpad eval5y.sh <iter>.
2026-12-27 01:05 (laptop +07): walk6y3 9000 (task ...-Walk6Y: walk5q + yanke_imitate every state + limb_floor collisions + fixed speed; behavior/walk-cdc-walk6y3-9000, model d32bf4c2b4e02cc46987094fc6e1308b) on the duck in walk AND stand_test, P5/D0/1000 (user: "nạp 9000 đi"). Earlier 12-26 tries: walk5y3 9450 knock-kneed + no get-up (teacher only as down-cost taught crouching); Yanke01 with P/D tuning rejected by user. walk6y3 training continues on the 5080 (pgid 927851) to 11000, ~10 s/it with shared GPUs.

2026-12-27 13:56 (laptop time): walk6r 12998 (sha 17337170…) deployed in walk + stand_test. Chain: walk6y3 9000 → walk6z (leg_side_bias hip roll ±2°/pitch ±3°, leg_even, leg_jerk) to 10999 → walk6r (+ fixed 0.5 m/s run command, Yanke neutral while running) to 12998. Contract lin_vel_x widened to ±0.6 by hand after pack_walk (pack_walk copies walk-yanke01's ±0.4). Sim: run cmd 0.5 → 0.32 m/s, walk 0.23, turn 1.0 rad/s, getup 98-99% @1 s. Web: tab Di chuyển "» Chạy" button / R key sends run:true → pad_drive RUN_VX 0.5.
Roulade roulade_y1 (Yanke01 roulade teacher, 6000 iters, 1024 envs): failed in sim (0% roll+up; 5999 rolls 42% but never stands). Not deployed; roulade slot still stock HD-1910 59e15d7b.

2026-12-27 evening (laptop +07): on the duck walk6r2 14997 (b868939d…, run cmd 0.6, web RUN_VX 0.6) in walk + stand_test; robotd [policy] accel_vx 0.8 (falls came from letting go of run: 0.6->0 in 0.2 s). Real run: ~20 forward stumbles/min (nose-down g_x→0.9, toe catches, knee tgt-q ~40°), sim said 0-2 % falls. walk6r3 (Walk6R3: run_calm = jerk x0.6 while running, 3.5 cm swing clearance, nose-down lean cost, run_progress 1.5) training from walk6r2 14997. User: run pose + few stumbles matter more than speed.
Roulade: roulade_y1 5999 rolled over the head nicely on the real duck but legs stayed straight (no tuck), walk net got it up. roulade_dagger (DAgger from Yanke) "tệ" on the real duck (sideways tilt 0.8); roulade_y3 (RL std 0.15 from DAgger) fell straight backward. User: NO DAgger, keep training with the teacher (y1 task, std 0.5) until it stabilizes — roulade_y4/y4b from y1 5999. Roulade slot currently y3 (2a0b7e3c…, bad).
