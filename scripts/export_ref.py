import sys
from pathlib import Path
import torch
from safetensors.torch import save_file

sys.path.insert(0, str(Path("scripts/Kronos_ref").resolve()))
from model import Kronos, KronosTokenizer

torch.manual_seed(42)

tokenizer = KronosTokenizer.from_pretrained("models/tokenizer").eval().float()
model = Kronos.from_pretrained("models/base").eval().float()

seq_len = 16
x = torch.randn(1, seq_len, 6, dtype=torch.float32)

# [minute, hour, weekday, day, month]
stamps = torch.tensor(
    [[[(i * 5) % 60, 10, 2, 15, 6] for i in range(seq_len)]],
    dtype=torch.long,
)

with torch.no_grad():
    s1_ids, s2_ids = tokenizer.encode(x, half=True)

    # Deterministic inference path (no multinomial sampling)
    logits_s1, context = model.decode_s1(s1_ids, s2_ids, stamps)
    pred_s1 = logits_s1.argmax(dim=-1)

    logits_s2 = model.decode_s2(context, pred_s1)
    pred_s2 = logits_s2.argmax(dim=-1)

    recon = tokenizer.decode([pred_s1, pred_s2], half=True)

tensors = {
    "x": x.contiguous(),
    "time_stamps": stamps.to(torch.uint32).contiguous(),
    "s1_ids": s1_ids.to(torch.uint32).contiguous(),
    "s2_ids": s2_ids.to(torch.uint32).contiguous(),
    "logits_s1": logits_s1.contiguous(),
    "logits_s2": logits_s2.contiguous(),
    "pred_s1": pred_s1.to(torch.uint32).contiguous(),
    "pred_s2": pred_s2.to(torch.uint32).contiguous(),
    "recon": recon.contiguous(),
}

out_path = Path("scripts/ref_tensors/ref.safetensors")
save_file(tensors, str(out_path))

for k, v in tensors.items():
    print(f"{k:12s} | {str(v.dtype):14s} | {list(v.shape)}")
print(f"\nSaved reference tensors to {out_path}")
