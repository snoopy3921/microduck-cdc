---
name: reid-choice
description: 2026-12-30 person re-ID for Follow - osnet_x0_25 (MSMT17) 6.6 ms on the RK3566 NPU INSTALLED ~02:54 with lock-on rules; untested on people
metadata:
  type: project
---
User asked for a re-ID so Follow keeps the right person. Timed on the duck next to detectd: osnet_x0_25 INT8 256x128 median 6.6 ms, 2.4 ms CPU, int8 vs float cosine 0.986 mean (HF anriha/osnet_x0_25_msmt17; batch 16 -> 1 needed). osnet_ain_x1_0 did not finish 60 runs in ~20 s (cause not checked; it has InstanceNorm), int8 cosine 0.95.
**Why:** published msmt17 -> market rank-1: x0_25 59.9 %, x1_0 66.6 %, ain_x1_0 70.1 %. Plain x1_0 not timed.
**How to apply:** accuracy from the duck's low view is unmeasured: needs pictures of 2-3 people before integrating. See [[walk7i-run]], [[detectd-person-cut]].

**Installed 2026-12-30 02:54** (robotd 850d4ffc, detectd --reid models/reid-osnet-x025.rknn, code robotd/src/follow_id.rs). User's rules: look 3 s before locking on (`id_look_s`), same 3 s to recognise one lost (unseen > 1 s), wait 5 s (`id_wait_s`) then forget; chirp when locked on (speaker 25 %, user). While looking the legs stand. A stranger in view is refused while the lost one is waited for; so taking a new person can need up to ~6 s.
id_same 0.6 from a few pictures only: same person 0.77-0.96 (altered copies), different 0.28-0.64. robot.state follow has id, id_same, id_other: record with 2-3 people and set it from those. User tests on 12-31.

**Rule corrected by the user the same night, robotd f5f55bb4 installed:** lost < 5 s and seen again = followed on at once (no second 3 s look; after > 1 s unseen they must score >= id_same); lost > 5 s = stand, forget, and the next person present is looked at 3 s and locked (chirp). memory_ms 5000: during the 5 s it goes on to where they were last. Replaces the "3 s again / up to ~6 s" lines above.
