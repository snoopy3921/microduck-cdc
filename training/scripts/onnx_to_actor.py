"""Turn a 61-512-256-128-14 ELU policy ONNX with a baked normalizer (rsl_rl export) into an actor-only checkpoint
that MicroduckOnPolicyRunner.load starts from (critic warm-up, fresh curriculum).

  python scripts/onnx_to_actor.py <policy.onnx> <template_model.pt> <out_model_0.pt> [--std 0.2]
"""
import argparse, onnx, torch
from onnx import numpy_helper
ap = argparse.ArgumentParser(); ap.add_argument("onnx"); ap.add_argument("template"); ap.add_argument("out")
ap.add_argument("--std", type=float, default=0.2); a = ap.parse_args()
m = onnx.load(a.onnx)
w = {t.name: torch.tensor(numpy_helper.to_array(t).copy()) for t in m.graph.initializer}
ours = torch.load(a.template, map_location="cpu", weights_only=False)["actor_state_dict"]
sd = {k: w[k].clone() for k in ours if k.startswith("mlp.")}
std = w["onnx::Div_24"]
sd["obs_normalizer._mean"] = w["obs_normalizer._mean"].clone()
sd["obs_normalizer._std"] = std.clone(); sd["obs_normalizer._var"] = std ** 2
c = ours["obs_normalizer.count"]
sd["obs_normalizer.count"] = torch.tensor(1e9 if c.dtype.is_floating_point else 10**9, dtype=c.dtype)
sd["distribution.std_param"] = torch.full_like(ours["distribution.std_param"], a.std)
assert sd.keys() == ours.keys(), sd.keys() ^ ours.keys()
for k in sd: assert sd[k].shape == ours[k].shape, k
torch.save({"actor_state_dict": sd, "iter": 0, "infos": {"source": a.onnx}}, a.out)
print("ok", a.out)
