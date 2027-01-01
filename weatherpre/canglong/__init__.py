"""The CAS-Canglong R5.1 forecast model of this group, with weights on Hugging Face.

CanglongR51  daily-step ensemble, 1.5 deg, 41 fields, 200 members, 42 days, with the R5.1-SR 0.25 deg super-resolution
             huggingface.co/LonghaoWang/CAS-Canglong-R5.1

Needs `pip install "weatherpre[canglong]"` (torch, safetensors, huggingface_hub)."""

def __getattr__(name):
    if name == "CanglongR51":
        from .r51 import CanglongR51; return CanglongR51
    raise AttributeError(name)

__all__ = ["CanglongR51"]
