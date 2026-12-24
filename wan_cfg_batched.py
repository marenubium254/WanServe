"""Opt-in batch construction for the Wan TI2V two-branch transformer call."""

import torch


BATCH_FIELDS = {
    "hidden_states": (5,),
    "timestep": (1, 2),
    "encoder_hidden_states": (3,),
    "encoder_hidden_states_image": (3,),
}
REQUIRED = {"hidden_states", "timestep", "encoder_hidden_states", "current_model", "return_dict"}
STATIC_FIELDS = {"current_model", "return_dict", "attention_kwargs"}


def pack_branches(positive, negative):
    """Return condition-first kwargs, original batch size and a fallback reason."""
    if negative is None or positive.keys() != negative.keys():
        return None, 0, "different branch arguments"
    if not REQUIRED <= positive.keys() or positive.keys() - BATCH_FIELDS.keys() - STATIC_FIELDS:
        return None, 0, "unsupported transformer argument"
    if positive["current_model"] is not negative["current_model"]:
        return None, 0, "different transformers"
    if positive["return_dict"] is not False or negative["return_dict"] is not False:
        return None, 0, "unsupported return format"
    for branch in (positive, negative):
        attention = branch.get("attention_kwargs")
        if attention is not None and (not isinstance(attention, dict) or attention):
            return None, 0, "custom attention arguments or masks"
    latent = positive["hidden_states"]
    if not isinstance(latent, torch.Tensor) or latent.ndim != 5 or latent.shape[0] == 0:
        return None, 0, "invalid latent batch"
    batch = latent.shape[0]
    tensors = {}
    for field, ndim in BATCH_FIELDS.items():
        if field not in positive:
            continue
        cond, uncond = positive[field], negative[field]
        if field == "encoder_hidden_states_image" and cond is None and uncond is None:
            continue
        if (
            not isinstance(cond, torch.Tensor)
            or not isinstance(uncond, torch.Tensor)
            or cond.ndim not in ndim
            or cond.shape[0] != batch
            or cond.shape != uncond.shape
            or cond.dtype != uncond.dtype
            or cond.device != latent.device
            or uncond.device != latent.device
            or cond.layout != torch.strided
            or uncond.layout != torch.strided
        ):
            return None, 0, f"incompatible {field}"
        tensors[field] = (cond, uncond)
    return {**positive, **{field: torch.cat(pair, dim=0) for field, pair in tensors.items()}}, batch, None


def predict_batched(pipeline, scale, positive, negative, normalize=False, output_slice=None):
    packed, batch, reason = pack_branches(positive, negative)
    if reason is not None:
        return None, reason
    prediction = pipeline.predict_noise(**packed)
    if not isinstance(prediction, torch.Tensor) or prediction.ndim < 2 or prediction.shape[0] != 2 * batch:
        raise RuntimeError("Wan transformer violated the batched tensor output contract")
    cond, uncond = prediction.split(batch, dim=0)
    if output_slice is not None:
        cond, uncond = cond[:, :output_slice], uncond[:, :output_slice]
    return pipeline.combine_cfg_noise(cond, uncond, scale, normalize), None
