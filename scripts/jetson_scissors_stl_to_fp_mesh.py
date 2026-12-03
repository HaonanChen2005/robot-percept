"""Convert the printed STL (binary, mm) to OBJ (m) for FP, and write replay configs that use it."""
import json, hashlib, os, struct, sys
import numpy as np
root = "/home/nvidia/foundationpose"; O = root + "/results/scissors-tag-fp-newprint-20261203"; R = root + "/results/scissors-tag-fp-newprint-stl-20261203"
os.makedirs(R + "/mesh_stl", exist_ok=True)
for part in ("bottom", "top"):
    b = open(f"{R}/scissors_{part}_xy_scaled_mm.stl", "rb").read(); n = struct.unpack("<I", b[80:84])[0]
    a = np.frombuffer(b[84:84 + 50 * n], dtype=np.dtype([("n", "<3f4"), ("v", "<9f4"), ("a", "<u2")]))
    tri = a["v"].reshape(-1, 3).astype(np.float64) / 1000.0
    uniq, inv = np.unique(np.round(tri, 9), axis=0, return_inverse=True); faces = inv.reshape(-1, 3) + 1
    dst = f"{R}/mesh_stl/{part}.obj"
    with open(dst, "w") as f:
        f.write(f"# from scissors_{part}_xy_scaled_mm.stl (mm -> m), no texture\n")
        for v in uniq: f.write(f"v {v[0]:.9f} {v[1]:.9f} {v[2]:.9f}\n")
        for t in faces: f.write(f"f {t[0]} {t[1]} {t[2]}\n")
    cfg = json.load(open(f"{O}/{part}-replay.json"))
    cfg["assets"]["mesh"] = {"path": os.path.relpath(dst, root), "sha256": hashlib.sha256(open(dst, "rb").read()).hexdigest()}
    cfg["mesh_note"] = f"printed scissors_{part}_xy_scaled_mm.stl converted mm->m, untextured"
    json.dump(cfg, open(f"{R}/{part}-replay.json", "w"), indent=1)
    print(part, n, "tris", len(uniq), "verts", "extent mm", ((uniq.max(0) - uniq.min(0)) * 1000).round(1))
