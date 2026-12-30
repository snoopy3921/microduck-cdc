---
name: duck-sudo
description: The duck's sudo password and the user's go-ahead to run installs on it myself
metadata:
  type: user
---

The sudo password of user radxa on the duck (duck-cb6b) is `<đã bỏ>` (user said so 2026-12-22: "từ lần sau m nhớ pass con vịt là <đã bỏ> nha, r tự làm cho t lun").

**Why:** the user does not want to type the deploy commands themselves.
**How to apply:** run deploy scripts with `DUCK_SUDO_PASS=<đã bỏ>` in the environment of the command only; never write it into the repo or a file in it. Still check the duck is lying limp before anything that restarts robotd. See [[duck-card-and-bus-2026-12-17]].
