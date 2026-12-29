"""Cut an Ultralytics YOLO (v8/11) ONNX before its DFL and build the .rknn detectd runs.

The RK3566 NPU has no softmax and no layout-changing reshape or transpose, so the runtime runs a
whole-head export's last layers on the CPU: on Pollen's person model that is half of rknn_run.
Cut, the model ends at the six head convolutions (per scale: the box branch's 4x16 DFL bins and
the class logits) and runs on the NPU throughout; detectd decodes (look::decode_cut).

    python cut_head.py model.onnx inputs_dir out_dir

inputs_dir holds 320x320 P6 model inputs (detectd --probe --dump-dir writes them): they quantise
the model to INT8 and check it. Needs rknn-toolkit2 at the duck's runtime version (2.3.2), onnx,
onnxruntime. Writes out_dir/cut.onnx, out_dir/cut.rknn and prints how the cut decode compares
with the whole model, float against float, on every input.
"""
import pathlib, sys
import numpy as np
import onnx, onnxruntime as ort

src, inputs, out = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2]), pathlib.Path(sys.argv[3])
out.mkdir(parents=True, exist_ok=True)
SIDE, BINS, THRESHOLD = 320, 16, 0.45

g = onnx.load(str(src)).graph
heads = []
for branch in ("cv2", "cv3"):
    for i in range(3):
        name = f"/model.23/{branch}.{i}/{branch}.{i}.2/Conv_output_0"
        assert any(name in n.output for n in g.node), name
        heads.append(name)
names = [heads[0], heads[3], heads[1], heads[4], heads[2], heads[5]]  # box, class per scale
cut = out / "cut.onnx"
onnx.utils.extract_model(str(src), str(cut), ["images"], names)

def load(p):
    b = p.read_bytes(); h = f"P6\n{SIDE} {SIDE}\n255\n".encode()
    assert b.startswith(h), p
    return np.frombuffer(b[len(h):], np.uint8).reshape(SIDE, SIDE, 3)

def nms(d, iou=0.45):
    d = sorted(d, key=lambda x: -x[0]); kept = []
    def ov(a, b):
        w = max(0, min(a[2], b[2]) - max(a[0], b[0])); h = max(0, min(a[3], b[3]) - max(a[1], b[1]))
        i = w * h; u = (a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - i
        return i / u if u > 0 else 0
    for x in d:
        if all(ov(k[1], x[1]) < iou for k in kept): kept.append(x)
    return kept

def decode_whole(o):
    o = o[0]; s = o[4]; idx = np.where(s >= THRESHOLD)[0]
    return nms([(float(s[i]), [o[0,i]-o[2,i]/2, o[1,i]-o[3,i]/2, o[0,i]+o[2,i]/2, o[1,i]+o[3,i]/2]) for i in idx])

def decode_cut(outs):
    dets = []
    for k in range(3):
        box, cls = outs[2*k][0], outs[2*k+1][0, 0]
        h, w = cls.shape; stride = SIDE / w
        for y, x in zip(*np.where(cls >= np.log(THRESHOLD / (1 - THRESHOLD)))):
            b = box[:, y, x].reshape(4, BINS); e = np.exp(b - b.max(1, keepdims=True))
            d = (e / e.sum(1, keepdims=True) * np.arange(BINS)).sum(1)
            ax, ay = x + 0.5, y + 0.5
            dets.append((float(1/(1+np.exp(-cls[y, x]))), [(ax-d[0])*stride, (ay-d[1])*stride, (ax+d[2])*stride, (ay+d[3])*stride]))
    return nms(dets)

files = sorted(inputs.glob("*.ppm"))
whole, part = ort.InferenceSession(str(src)), ort.InferenceSession(str(cut))
worst, n = 0.0, 0
for f in files:
    x = (load(f).astype(np.float32) / 255).transpose(2, 0, 1)[None]
    a, b = decode_whole(whole.run(None, {"images": x})[0]), decode_cut(part.run(None, {"images": x}))
    assert len(a) == len(b), (f, a, b)
    for (sa, ba), (sb, bb) in zip(a, b):
        worst = max(worst, abs(sa - sb), *[abs(p - q) for p, q in zip(ba, bb)]); n += 1
print(f"float: cut decode == whole model on {len(files)} inputs, {n} boxes, worst difference {worst:.2e}")

from rknn.api import RKNN
cal = out / "cal"; cal.mkdir(exist_ok=True)
for f in files:
    np.save(cal / (f.stem + ".npy"), load(f).transpose(2, 0, 1)[None])  # NCHW, as the toolkit wants an .npy
(out / "dataset.txt").write_text("".join(f"{p.resolve()}\n" for p in sorted(cal.glob("*.npy"))))
r = RKNN(verbose=False)
import os
algo = os.environ.get("QUANT", "normal")  # normal | mmse | kl_divergence
r.config(mean_values=[[0, 0, 0]], std_values=[[255, 255, 255]], target_platform="rk3566", quantized_algorithm=algo)
assert r.load_onnx(model=str(cut)) == 0
assert r.build(do_quantization=True, dataset=str(out / "dataset.txt")) == 0
assert r.export_rknn(str(out / f"cut-{algo}.rknn")) == 0
print("wrote", out / f"cut-{algo}.rknn")
