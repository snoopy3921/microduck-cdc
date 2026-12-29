#!/usr/bin/env python3
# Add a 1640x1232 (imx219_cdc's 2x2 binned whole picture) LSC resolution to an rkaiq IQ file: the 3280x2464
# tables (the same part of the sensor) with sector sizes halved.
import json, sys, copy
src, dst = sys.argv[1], sys.argv[2]
j = json.load(open(src))
l = j["main_scene"][0]["sub_scene"][0]["scene_isp21"]["lsc_v2"]
res = l["common"]["resolutionAll"]
if not any(r["name"] == "1640x1232" for r in res):
    full = next(r for r in res if r["name"] == "3280x2464")
    half = lambda v, total: [total // len(v) + (1 if i % 2 and total % len(v) else 0) for i in range(len(v))]
    sx, sy = sum(full["lsc_sect_size_x"]) // 2, sum(full["lsc_sect_size_y"]) // 2
    res.append({"name": "1640x1232", "lsc_sect_size_x": half(full["lsc_sect_size_x"], sx), "lsc_sect_size_y": half(full["lsc_sect_size_y"], sy)})
    l["common"]["resolutionAll_len"] = len(res)
    tabs = l["tbl"]["tableAll"]
    for t in [t for t in tabs if t["resolution"] == "3280x2464"]:
        n = copy.deepcopy(t); n["resolution"] = "1640x1232"; n["name"] = t["name"].replace("3280x2464", "1640x1232"); tabs.append(n)
    l["tbl"]["tableAll_len"] = len(tabs)
print([ (r["name"], sum(r["lsc_sect_size_x"]), sum(r["lsc_sect_size_y"])) for r in res], len(l["tbl"]["tableAll"]))
json.dump(j, open(dst, "w"), indent=1)
