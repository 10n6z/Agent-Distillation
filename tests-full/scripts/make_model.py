#!/usr/bin/env python3
"""Write gpt-oss-120b-ctx32k into our private Ollama store without `ollama create`.

`ollama create` (0.40.16) sets the mtime of every layer it reuses, and the shared blobs in /gpt-lab/ollama/models
belong to the ollama user, so it fails. The model is the shared gpt-oss:120b (weights, template, license
symlinked) with our own params blob from configs/Modelfile.gpt-oss-120b-ctx32k (num_ctx, temperature, seed) and
a config blob listing those layers.

  python3 -I scripts/make_model.py <store> <shared store> <Modelfile>
"""
import hashlib
import json
import os
import sys
from pathlib import Path

store, shared, modelfile = map(Path, sys.argv[1:4])
SRC = "manifests/registry.ollama.ai/library/gpt-oss/120b"
DST = "manifests/registry.ollama.ai/library/gpt-oss-120b-ctx32k/latest"

params = {}
for line in modelfile.read_text().splitlines():
    w = line.split()
    if len(w) == 3 and w[0] == "PARAMETER":
        params[w[1]] = int(w[2]) if w[2].lstrip("-").isdigit() else float(w[2])
assert set(params) == {"num_ctx", "temperature", "seed"}, params


def put(data: bytes) -> dict:
    d = "sha256:" + hashlib.sha256(data).hexdigest()
    p = store / "blobs" / d.replace(":", "-")
    if not p.exists():
        p.write_bytes(data)
    return d


m = json.loads((shared / SRC).read_text())
(store / "blobs").mkdir(parents=True, exist_ok=True)
for x in [m["config"], *m["layers"]]:  # shared blobs as symlinks
    link = store / "blobs" / x["digest"].replace(":", "-")
    if not link.exists():
        os.symlink(shared / "blobs" / link.name, link)

pblob = json.dumps(params, sort_keys=True).encode()
layers = [x for x in m["layers"] if x["mediaType"] != "application/vnd.ollama.image.params"]
layers.append({"mediaType": "application/vnd.ollama.image.params", "digest": put(pblob), "size": len(pblob)})
cfg = json.loads((shared / "blobs" / m["config"]["digest"].replace(":", "-")).read_text())
cfg["rootfs"]["diff_ids"] = [x["digest"] for x in layers]
cblob = json.dumps(cfg).encode()
out = dict(m, config=dict(m["config"], digest=put(cblob), size=len(cblob)), layers=layers)
dst = store / DST
dst.parent.mkdir(parents=True, exist_ok=True)
dst.write_text(json.dumps(out))
print(dst, params)
