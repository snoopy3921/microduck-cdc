---
name: hd1910-models-only
description: "User wants only HD-1910-trained models with HD-1910 settings on the duck; the image's stock /opt/robot/policies/current set is XL330"
metadata:
  node_type: memory
  type: project
  originSessionId: ef7998ca-405d-4552-91b3-e9cb9d7632bd
  modified: 2026-12-18T03:36:48.820Z
---

On 2026-12-18 the user asked that the duck run only models trained for the Feetech HD-1910 and run them with HD-1910 settings (servo P 5 from the walk contract, the replica's registered skill values).

Found on the duck: `/opt/robot/policies/current` (seed-v5, `pollen-robotics/microduck-policies` v5) says `servos: xl330`, so never use it. HD-1910 sets are `/opt/robot/feetech-ft5-r5/models/*` (replica, Pollen microduck_rl 8d0db749 in the vendor Studio, or the replica's own engine for sitstand), Studio actions in `/var/lib/microduck-studio/models/actions/*` (crouch from Ley-WL, idle_chest, hop_stable, handstand) and our getup. `/opt/robot/feetech-ft5-r5/roller/*` is HD-1910 but needs wheels, so leave it out on a duck that stands on its feet.

**Why:** the duck has HD-1910 servos; XL330-trained or wheel models would not transfer.
**How to apply:** before adding a model, check its manifest/contract servo field and source; keep the replica's per-skill values. See [[duck-card-and-bus-2026-12-17]].
