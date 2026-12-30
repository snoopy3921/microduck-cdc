"""Package one of our skill ONNX exports with the stock HD-1910 skill's sidecars (same 61/14 layout, same command
encoding), the hashes rewritten for our model.
  python scripts/pack_skill.py <policy.onnx> <stock skill dir> <out dir> <run label> <iteration>
"""
import hashlib, json, shutil, sys
from pathlib import Path
onnx, src, out, label, it = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), sys.argv[4], int(sys.argv[5])
out.mkdir(parents=True, exist_ok=True); shutil.copy(onnx, out / 'policy.onnx')
sha = hashlib.sha256((out / 'policy.onnx').read_bytes()).hexdigest()
def sub(o):
    if isinstance(o, dict): return {k: (sha if k in ('model_sha256', 'onnx_sha256') else sub(v)) for k, v in o.items()}
    if isinstance(o, list): return [sub(v) for v in o]
    return o
for f in sorted(src.glob('*.json')):
    if f.name == 'model-info.json': continue
    d = sub(json.load(open(f)))
    if f.name in ('deployment-contract.json', 'manifest.json'):
        d['cdc_source'] = {'repo': 'microduck-cdc-train', 'run': label, 'iteration': it, 'onnx_sha256': sha}
    json.dump(d, open(out / f.name, 'w'), indent=1, ensure_ascii=False)
json.dump({'name': f'{label} {it} (microduck-cdc, our duck model)', 'source_filename': str(onnx)}, open(out / 'model-info.json', 'w'), indent=1)
print(sha)
