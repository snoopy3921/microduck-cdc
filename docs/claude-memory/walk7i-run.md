---
name: walk7i-run
description: 12-29 22:25 walk7i training (neck +12 deg, 30 g heavier beak, walking forward/back AND turning combined) from walk7hg2 30993, and the first real Follow recording's numbers
metadata:
  type: project
---
User 12-29 ~22:10: the duck often falls forward; wants the neck held higher so get-up is reliable; says the beak may weigh some tens of grams more. Then: turning alone is fine, what is missing is forward/back and left/right COMBINED smoothly.

walk7i (task ...MidLag-Walk7I, 5080 GPU 1, 3000 it from walk7hg2 30993, log _local/velstand_walk7i.log): neck pay at HOME+12 deg (was +5), head load random 30-110 g (was 0-80), half the draws are Follow-like (25 % forward+turn, 15 % back+turn, 10 % small turns on the spot, |wz| 0.15-1.5), new command every 1.5-5 s, linear turn_progress pay 2.0.

Why: walk7hg2 never saw a mixed command. Sim (scripts/eval_follow_turn.py): on the spot 0.2-0.6 rad/s -> ~0, 2.0 -> 1.75; turning while walking gets 50-80 %.
Real recording (train repo) _local/getup/walk_follow_7hg2_1229_2.jsonl: turns while walking reach ~0.55 of the command, on the spot at 2.0 -> 1.8. One forward trip at 90.5 s (up again in ~1.2 s), neck at 25 deg. ToF measured 370 of 429 looks (86 %), so fusion works after the 180 deg turn; still 16 re-locks in ~65 s.

22:35 restarted with rise_head_forward (-5): user said the get-up dips the head. Real get-up at 42.6 s: trunk 67 -> 16 deg with the head told 82, at 50-59 deg (HOME 20). Now charged from 75 deg of tilt down to standing, except what a head command asks.

**How to apply:** before deploy run eval_walk7h, eval_follow_turn, eval_faceup against 7hg2, and sim2real_report.
12-29: head_yaw read 6.24 rad (one turn too many) after one boot; a reboot fixed it. Read q[7] before letting the duck stand.
See [[walk7h-follow-run]], [[follow-kalman]], [[velstand-hd1910-run]].

12-29 23:25: the duck is back on walk7hbt (user: smoother head, runs faster). walk7i continues walk7hg2, so compare with walk7hbt: _local/eval7i_hbt_*.log and eval7i_rise.log on the 5080. The get-up head dip is in walk7hbt too: 14 get-ups, head 68-89 deg while rising, 4 fell back. Foot friction is not the cause (sim 0.25-1.0 same dip).

**2026-12-30 00:24: walk7i 33992 + Follow cascade INSTALLED** (user: "nạp cả 2 đi"), untested on the duck. Model 697b3692f5e22a1f77811c49bb9b0bfd, release 20261230-012440-4a9a9085.
Roll back the walk: walk7hbt = e4048556b02336fbf984cff90b489c37 in walk + stand_test.
- Sim vs walk7hbt: get-up head max 35 deg (72), walk 0.3 + turn 0.4 -> 0.43 (0.20 to the right), back 0.2 -> 0.17 (0.02), but top speed 0.21 at a 0.6 command (0.39).
- sim2real report FAILED get-up: sitting 82.8 %, tumbled 93.0 %, face_up 94.9 % (walk7hbt 100 % everywhere); user knew.
- If the duck likes it but is too slow: same changes trained from walk7hbt.
**Cascade** (follow.rs, uncommitted): k_head 1.5 integrates what the head misses (the real head reached ~42 % of its command), k_yaw 1.2 on the bearing, turn_lead 0.7, vyaw_max 1.5; state has head_trim_deg.
Found: Follow sent absolute joint angles where the policy takes offsets from HOME (20 deg); fixed in follow.rs, laser.rs and soccer.rs still have it.
The install put [follow] enabled back to false (it was true on the duck from the web).
12-30 01:40: user tried the cascade with walk7i: "khá ổn á, mà người chạy thì ko theo đúng k" (I had NOT recorded it). Speed is the limit now: walk7i 0.21 m/s in sim.
**2026-12-30 ~02:00** user: current walk is ok, NO retraining ("bản hiện tại ok rồi"). Built and tested, NOT installed yet (duck was up): head yaw range 80 -> 120 deg (pack _local/pack_walk7i_yaw120: only the two sidecars differ, copy into the duck's models/697b...; sim 0-3 % falls) and `[follow] avoid` (follow.rs Obstacles: head-ToF points remembered 3 s, steer round, stop if none clear; simulated posts pass). ToF sees only 22 deg each side of the head's look. Looking down does not work while walking. Idea for next: camera+ToF depth (small monocular net scaled by ToF).
**2026-12-30 01:50 INSTALLED** head yaw 120 + avoid (release 20261230-014956-49cf5693; old sidecars models-backup/697b...-yaw80). User: "bám ok á".
Recording _local/getup/follow_7i_cascade_1230_2.jsonl (180 s, 0 falls) vs 7hg2 the evening before: turn gain 0.43 -> 0.85 (lag 0.3 s), head yaw gain 0.41 -> 0.71, max 91 deg; person in sight 44 -> 51 %; sideways miss med 9.9 -> 12.7 deg (user tried the sides, not the same test);
person 11 deg below the middle with the pitch trim at its limit 58 % of the time (policy will not look down walking).
Avoidance ran 57 s, never "blocked"; it stalls: 11-17 s told vx ~0.01 wz ~0.1, and at 47-61 s the way flipped -55..70 deg. Fix proposed (min. turn on the spot, commit to one side, creep), user earlier said "thôi ko sao" to changes.
**2026-12-30 ~02:40 camera/ToF fusion rewritten, INSTALLED ~02:50 (user: nạp), untested on the duck** (user: "phải giữ khoảng cách với target... fusion dc cảnh với tof, match cùng timestamp"). Cause of the stalls: the person's place jumped 42 times in 14 s (0.03-3.7 m) and their legs were taken for an obstacle; the ToF used the newest frame with the current pose, not the picture's moment.
Now: ToF frame matched to the picture (<=70 ms, each with its own pose), returns inside the person's box at their distance = person, the rest = obstacles; ToF distance outranks the foot ray for 1 s; covered feet no longer drop the person; keeps to one side; min 0.6 rad/s on the spot (walk7i: 0.2 -> 0, 0.4 -> 0.26, 0.6 -> 0.64); person_stop_m 0.30 -> 0.40, vx_back_max 0.25. No depth net needed yet.
Recording follow_7i_fusion_1230_1.jsonl (fusion installed, 180 s, 0 falls) vs the run before: person in sight 51 -> 72 %, new locks 25 -> 16, going round 57 -> 15 s (longest 14.0 -> 3.9 s), ToF vs track |diff| 90 % 0.37 -> 0.06 m; vertical still 11 deg low (trim at limit 53 %).
User 2026-12-30: no front guard ("ko cần gắn thêm chặn"); asks about re-ID. Recordings: 2+ people in view in 12 of 5433 looks (79 of 5663 the run before), so losses there were not mix-ups; re-ID matters for demos with several people. Not started.
**2026-12-30 ~11:00 pull-back past 80 deg, INSTALLED (release 8f20cfab; before: 20261230-020437-f5f55bb4), untested on the duck** (user: "80 độ thì quay bth, ra khỏi 80 độ cho chân kéo mạnh hơn để đưa về tâm", tâm = head yaw 0 to the trunk). `[follow] pull_deg` 80, `vyaw_pull` 2.0 (follow.rs `pulling`): stops walking, turns on the spot until 10 deg off. Loop sim: 90 deg -> within 15 deg in 0.88 s (was 1.30), overshoot ~11 deg. Under 80 deg unchanged.
Measured on follow_7i_fusion_1230_1: turn command at its 1.5 cap only 5.9 % of the time; walking, told 1.0-1.4 the real trunk turned ~0.55-0.6 (sim gives all of it).
walk7i on the spot in sim: told 2.0 -> 1.9 both ways, 0 falls. Duck on its own hotspot = 10.42.0.1 (Tailscale offline then).
