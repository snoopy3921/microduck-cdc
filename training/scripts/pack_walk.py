"""Package an exported velstand ONNX for robotd's walk slot, from walk-yanke01's sidecars."""
import hashlib, json, shutil, sys
from pathlib import Path
import onnx
onnx_path, out, label, iteration = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3], int(sys.argv[4])
src = Path('/home/giahuy/workspace/RL/microduck-cdc/behavior/walk-yanke01')
out.mkdir(parents=True, exist_ok=True)
shutil.copy(onnx_path, out / 'policy.onnx')
sha = hashlib.sha256((out / 'policy.onnx').read_bytes()).hexdigest()
meta = {p.key: p.value for p in onnx.load(out / 'policy.onnx').metadata_props}
names = meta['joint_names'].split(',')
home = [float(x) for x in meta['default_joint_pos'].split(',')]
def sub_sha(o):
    if isinstance(o, dict):
        return {k: (sha if k in ('model_sha256', 'onnx_sha256') else sub_sha(v)) for k, v in o.items()}
    if isinstance(o, list):
        return [sub_sha(v) for v in o]
    return o
c = sub_sha(json.load(open(src / 'deployment-contract.json')))
c['onnx_metadata'] = meta
# walk-yanke01's contract carries the head_pose range of its curriculum's first stage (yaw +-0.07 rad) and robotd clamps
# head commands to it, so follow / the gamepad could not turn the head (2026-12-29). Our velstand runs end the curriculum at
# these ranges (head_pose_range, step 48000): neck pitch, head pitch, head yaw, head roll.
# 2026-12-30 head yaw 1.4 -> 2.1 (user: "mở thêm góc đầu"): untrained past 1.4, but in sim (scripts/eval_head_range.py) walk7i and
# walk7hbt go to 111 / 105 deg standing at a 120 deg command, 88 / 106 walking, no more falls.
HEAD = [[-1.1, 1.1], [-1.1, 1.1], [-2.1, 2.1], [-0.31, 0.31]]
c['commands']['head_pose']['ranges'] = HEAD
# Its twist ranges are walk-yanke01's too (x +-0.4, y +-0.3, yaw +-1.0): robotd clamped our run (0.6) to 0.4 and our
# turns (1.5, walk7: 2.0) to 1.0, where the fixed-set policies turn 0.2-0.7 rad/s. Ours: back 0.4, forward/run 0.6,
# turn 2.0, no sidestep (never trained).
c['commands']['twist']['ranges'].update(lin_vel_x=[-0.4, 0.6], lin_vel_y=[0.0, 0.0], ang_vel_z=[-2.0, 2.0])
for j in c['model']['joints']:
    if j['name'] in names:
        j['home_rad'] = home[names.index(j['name'])]
c['runtime_home_rad'] = home
# robotd matches the contract's task id with the manifest's and keys its velstand handling on the stock id.
c['cdc_source'] = {'repo': 'microduck-cdc-train', 'run': label, 'iteration': iteration, 'onnx_sha256': sha,
                   'note': 'trained for our duck (HD-1910, 822 g, fan, real latencies); sidecars from walk-yanke01 with this HOME, unfiltered, scale 1'}
json.dump(c, open(out / 'deployment-contract.json', 'w'), indent=1, ensure_ascii=False)
r = sub_sha(json.load(open(src / 'deployment-runtime.json')))
r['source_iteration'] = iteration; r['training_step'] = iteration * 24
# robotd applies deployment-runtime.json AFTER the contract, and walk-yanke01's sets head_pose to [0, 0] on every joint:
# that, not only the contract, is what held the head dead still under Follow (2026-12-29). Same ranges as the contract.
r['commands']['head_pose'] = HEAD
json.dump(r, open(out / 'deployment-runtime.json', 'w'), indent=1)
e = sub_sha(json.load(open(src / 'deployment-execution.json')))
e.update(action_scale=1.0, head_lowpass=1.0, legs_lowpass=1.0)
json.dump(e, open(out / 'deployment-execution.json', 'w'), indent=1)
m = sub_sha(json.load(open(src / 'manifest.json')))
m['name'] = f'velstand-cdc-{label}-{iteration}'
m['description'] = 'HD-1910 Microduck (ours): walk and stand, trained with our masses and latencies'
json.dump(m, open(out / 'manifest.json', 'w'), indent=1, ensure_ascii=False)
print(sha, 'home', home)
