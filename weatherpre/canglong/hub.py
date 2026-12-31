"""Files from a Hugging Face repository or from a local folder with the same layout."""
from __future__ import annotations
from pathlib import Path

def fetch(source, name: str, revision=None) -> Path:
    p = Path(source)
    if p.is_dir():
        if not (p / name).exists(): raise FileNotFoundError(p / name)
        return p / name
    from huggingface_hub import hf_hub_download
    return Path(hf_hub_download(str(source), name, revision=revision))

def autocast(device):
    """bf16, the precision both models were trained and evaluated in. Cards without native bf16 (such as the T4) cannot run
    bf16 convolutions, so they and the CPU use float32: slower, not less exact."""
    import torch
    on = torch.device(device).type == "cuda" and torch.cuda.is_bf16_supported(including_emulation=False)
    return torch.autocast("cuda", dtype=torch.bfloat16, enabled=on)
