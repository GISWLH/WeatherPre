"""The CAS-Canglong forecast models of this group, with weights on Hugging Face.

CanglongV6   weekly model, 0.25 deg, 76 fields, 4 members, weeks 1-6      huggingface.co/LonghaoWang/CAS-Canglong-V6
CanglongR51  daily-step ensemble, 1.5 deg, 41 fields, 200 members, 42 days, with the R5.1-SR 0.25 deg super-resolution
             huggingface.co/LonghaoWang/CAS-Canglong-R5.1

Needs `pip install "weatherpre[canglong]"` (torch, safetensors, huggingface_hub)."""

def __getattr__(name):
    if name == "CanglongV6":
        from .v6 import CanglongV6; return CanglongV6
    if name == "CanglongR51":
        from .r51 import CanglongR51; return CanglongR51
    raise AttributeError(name)

__all__ = ["CanglongV6", "CanglongR51"]
