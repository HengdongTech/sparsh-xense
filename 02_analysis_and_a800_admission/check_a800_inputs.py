"""CPU-only verification of cached Sparsh v2 backbones and episode manifest."""

import hashlib
import json
import subprocess
import sys
from importlib.metadata import version
from pathlib import Path

import torch
from safetensors import safe_open

import run_sparsh_xtac_v2 as runner


def main():
    repo, archive, base = (Path(arg).resolve(strict=True) for arg in sys.argv[1:])
    assert subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip() == runner.SPARSH_PINNED_COMMIT
    subprocess.run(["git", "-C", str(repo), "diff", "--quiet", "HEAD", "--"], check=True)
    sys.path.insert(0, str(repo))
    runner.install_xformers_stub_if_needed()
    from tactile_ssl.model import vit_base

    assert Path(sys.modules[vit_base.__module__].__file__).resolve().is_relative_to(repo)
    receipt = json.loads((archive / "RESULT_SPARSH_V2.json").read_text())
    manifest = json.loads((archive / "split_manifest.json").read_text())
    hashes = dict(line.split(maxsplit=1)[::-1] for line in (archive / "SHA256SUMS").read_text().splitlines())
    for name in ("RESULT_SPARSH_V2.json", "split_manifest.json"):
        assert runner.sha256_file(archive / name) == hashes[name]
    assert receipt["sparsh_commit"] == runner.SPARSH_PINNED_COMMIT and receipt["sealed_episodes_used"] == 0
    totals = [0, 0, 0]
    assert [store["task"] for store in manifest["stores"]] == [item[0] for item in runner.TACVERSE_OXT_ZIPS]
    for store in manifest["stores"]:
        groups = [store[f"{role}_episodes"] for role in ("train", "dev", "sealed")]
        assert sorted(sum(groups, [])) == list(range(store["n_episodes"]))
        totals = [total + len(group) for total, group in zip(totals, groups)]
    print(f"Manifest seed={manifest['seed']} train/dev/sealed={totals}; no dataset frames opened", flush=True)

    torch.set_num_threads(2)
    pixels = torch.rand((1, 6, 320, 240), generator=torch.Generator().manual_seed(42))
    weights = [("base", base, "dino_base", runner.SPARSH_WEIGHTS["dino_base"][2])]
    for role in ("student", "teacher"):
        path = archive / f"sparsh_dino_xtac_{role}_adapted.safetensors"
        assert hashes[path.name] == receipt["phase_a2_ssl_adaptation"][f"{role}_ckpt_sha256"]
        weights.append((role, path, "adapted_dino", hashes[path.name]))
    for role, path, variant, expected in weights:
        assert runner.sha256_file(path) == expected
        model = runner.load_sparsh_backbone(path, variant, "cpu")
        with safe_open(path, framework="pt", device="cpu") as file, torch.inference_mode():
            output = model(pixels)
            assert output.shape == (1, 300, 768) and torch.isfinite(output).all()
            print(role, expected, len(file.keys()), "strict CPU reload, synthetic 230400/230400 finite", hashlib.sha256(output.contiguous().numpy().tobytes()).hexdigest(), flush=True)
        del model
    print(sys.version.split()[0], {name: version(name) for name in ("torch", "safetensors", "einops", "omegaconf")})


if __name__ == "__main__":
    main()
