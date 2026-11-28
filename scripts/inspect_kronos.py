import json
import struct
from pathlib import Path
from huggingface_hub import hf_hub_download

TARGETS = [
    ("NeoQuasar/Kronos-Tokenizer-base", Path("models/tokenizer")),
    ("NeoQuasar/Kronos-base", Path("models/base")),
]

def read_safetensors_header(path: Path) -> dict:
    with open(path, "rb") as f:
        header_len = struct.unpack("<Q", f.read(8))[0]
        header_bytes = f.read(header_len)
    return json.loads(header_bytes.decode("utf-8"))

for repo_id, out_dir in TARGETS:
    print(f"=== {repo_id} ===")
    for filename in ("config.json", "model.safetensors"):
        hf_hub_download(
            repo_id=repo_id,
            filename=filename,
            local_dir=str(out_dir),
        )

    cfg = json.loads((out_dir / "config.json").read_text(encoding="utf-8"))
    print("config.json:")
    print(json.dumps(cfg, indent=2))

    header = read_safetensors_header(out_dir / "model.safetensors")
    tensors = {k: v for k, v in header.items() if k != "__metadata__"}
    print(f"\nTensors ({len(tensors)}):")
    for name in sorted(tensors.keys()):
        meta = tensors[name]
        print(f"  {name:55s} | {meta['dtype']:4s} | {meta['shape']}")
    print()
