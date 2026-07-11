from sticky.models.factories import (
    bitdiff,
    ddpm,
    discrete_baselines,
    md4,
    mdlm,
    sjd,
)

MODEL_BUILDERS = {
    "md4": md4.build_model,
    "mdlm": mdlm.build_model,
    "sjd": sjd.build_model,
    "bitdiff": bitdiff.build_model,
    "ddpm": ddpm.build_model,
}
