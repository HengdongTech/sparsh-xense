"""使用 holdon2 本地 TacVerse 最终检查点在固定测试集上重建完整触觉图。"""
import json
from pathlib import Path
import sys
import numpy as np
from PIL import Image
from types import SimpleNamespace

root = Path.home() / "Projects/TacVerse-xtac-umi-g1-head-view"
sys.path.insert(0, str(root))
import train_sparsh_150_fast as training
import train_head_view_ssl_resilient as data
from read_head_view_batch import compute_diff, preprocess_official_43 as preprocess
import torch

run = root / "ssl-run-20261212-tacverse-2ep"
out = Path(__file__).resolve().parent
data.ROOT = root.parent / "TacVerse-full"
split = json.loads((run / "split_manifest.json").read_text())
cache = np.load(run / "ssl_pairs_u8.npy", mmap_mode="r")
val = np.asarray(split["splits"]["val"])
indices = val[np.linspace(0, len(val)-1, 448, dtype=int)]
original = json.loads((out / "epoch150/results.json").read_text())
slots = [r["slot"] for r in original["samples"]]
assert set(slots).issubset(split["splits"]["test"])
print("开始复测", torch.cuda.get_device_name(), flush=True)
statefile = run / "training_state_latest.pt"
digest = training.sha256(statefile)
assert digest == "cdc68686a6adea8f20663d1da5f786cd0757fc71e9ce7ab54a8a7ac34588ec3a"
state = torch.load(statefile, map_location="cpu", weights_only=False, mmap=True)
assert state["step"] == 279000 and state["split_sha256"] == training.sha256(run / "split_manifest.json")
training.setup_attention()
net = training.vit_base(img_size=[320, 240], patch_size=16, in_chans=6,
                        num_register_tokens=1, pos_embed_fn="sinusoidal")
prefix = "teacher_encoder.backbone."
net.load_state_dict({k[len(prefix):]: v for k,v in state["model"].items() if k.startswith(prefix)}, strict=True)
probe = training.DecoderImage(in_chans=6, img_size=[320,240], patch_size=16,
                              input_embed_dim=768, embed_dim=192, depth=4)
probe.load_state_dict(state["decoder"], strict=True)
module = SimpleNamespace(teacher_encoder={"backbone":net.eval().cuda()})
probe.eval().cuda()
@torch.inference_mode()
def evaluate(ids):
    values = []
    for i in range(0, len(ids), 8):
        x = training.get_batch(cache, ids[i:i+8])
        loss, patches = training.probe_forward(module, probe, x)
        prediction = training.patches_to_image(patches.float(), 16, (320,240))
        torch.testing.assert_close((prediction-x).square().mean(),loss)
        values.append(float(loss))
    mse = float(np.mean(values))
    return dict(samples=len(ids), mse=mse, psnr=float(-10*np.log10(mse)))

test_scores = evaluate(slots)
print("八组测试完成", test_scores,flush=True)
val_scores = evaluate(indices)
log = json.loads((run / "validation.jsonl").read_text().splitlines()[-1])
report = dict(step=state["step"], digest=digest, validation=val_scores, test8=test_scores,
              val_log_mse=log["reconstruction_mse"], test8_original_mse=original["six_channel_mse"],
              slots=slots, val_slots=[int(n) for n in indices])
(out / "retest.json").write_text(json.dumps(report,indent=2))
print(json.dumps({k:v for k,v in report.items() if k!="val_slots"}),flush=True)
