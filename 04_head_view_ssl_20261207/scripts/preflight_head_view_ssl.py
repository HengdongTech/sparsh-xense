"""验证曾失败的视频采样与真实 GPU 优化步骤，再允许完整训练启动。"""

import gc
import json
import os
import sys

import numpy as np
import torch

import train_head_view_ssl_resilient as training
from read_head_view_batch import compute_diff, preprocess_official_43


if not torch.cuda.is_available():
    raise SystemExit('CUDA 不可用，无法启动训练。')
training.say(f'预检 GPU：{torch.cuda.get_device_name(0)}')
video = training.ROOT / 'xtac-umi-g1-remove-oring-b/videos/observation.images.right_tactile_right/chunk-000/file-000.mp4'
items = [item for item in training.plan_dataset('xtac-umi-g1-remove-oring-b') if item['video'] == video]
needed = [stamp for item in items for stamp in item['times'].values()]
frames = training.decode_times(video, needed, items[0]['fps'])
assert len(frames) == len(set(needed)), '视频采样未取齐全部目标帧。'
assert all(frame.shape == (400, 700, 3) for frame in frames.values()), '视频帧尺寸异常。'
samples = []
for index in np.linspace(0, len(items) - 1, 32, dtype=int):
    item = items[int(index)]
    background = frames[item['times']['background']]
    current = preprocess_official_43(compute_diff(frames[item['times']['current']], background, offset=0.5))
    previous = preprocess_official_43(compute_diff(frames[item['times']['previous']], background, offset=0.5))
    samples.append(np.transpose(np.concatenate([current, previous], axis=2), (2, 0, 1)))
pairs = np.stack(samples)
del frames, samples
gc.collect()

os.environ.setdefault('XFORMERS_DISABLED', '1')
os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')
sys.path.insert(0, str(training.SPARSH_SRC))
sys.path.insert(0, str(training.RUNNER.parent))
import run_sparsh_xtac_v2_train_20261207 as runner

runner.install_xformers_stub_if_needed()
out = training.OUT / 'preflight'
out.mkdir(parents=True, exist_ok=True)
summary = runner.run_official_dino_ssl_adaptation(
    training.BASE_WEIGHTS, pairs, out_dir=out, device='cuda',
    amp_dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16,
    ssl_steps=2, unfreeze_last_k=4,
)
(out / 'result.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2) + '\n')
training.say('PREFLIGHT_OK 视频回归验证、GPU 优化及权重保存重载均通过。')
