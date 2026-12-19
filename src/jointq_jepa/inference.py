"""Predict SoS and attenuation maps using experiment-specific input scaling."""

import numpy as np
import torch

from .util import load_model, project_root, read_json


def prepare_iq(iq, experiment, norm, *, domain=None, normalized=False):
    """Use one complex RMS per rat frame or the simulation training-domain scale."""
    if experiment == "rat_liver":
        if domain is not None or normalized:
            raise ValueError("rat_liver computes its own frame RMS. Omit --domain and --normalized-input.")
    elif experiment == "simulation":
        if (domain is not None) == normalized:
            raise ValueError("For simulation, specify either --domain or --normalized-input")
        if domain is not None and domain not in ("feigin", "quasos"):
            raise ValueError("Simulation domains are feigin and quasos")
    else:
        raise ValueError("Select simulation or rat_liver")

    values = np.asarray(iq)
    if np.iscomplexobj(values):
        if values.ndim == 2:
            values = values[None]
        if values.ndim != 3 or values.shape[1:] != (2048, 64):
            raise ValueError("Expected complex IQ [N,2048,64]")
        values = np.stack((values.real, values.imag), axis=1)
    elif values.ndim == 3:
        values = values[None]
    values = np.asarray(values, dtype=np.float32)
    if values.ndim != 4 or values.shape[1:] != (2, 2048, 64) or len(values) == 0:
        raise ValueError("Expected real I/Q [N,2,2048,64]")
    if experiment == "rat_liver":
        # Sum I and Q power, then average over time and receivers, including the zero tail.
        power = np.square(values, dtype=np.float64).sum(axis=1)
        scale = np.sqrt(power.mean(axis=(1, 2))).astype(np.float32)
        if not np.isfinite(scale).all() or (scale <= 0).any():
            raise ValueError("Each rat_liver frame must have finite, positive IQ RMS")
        values = values / scale[:, None, None, None]
    elif domain is not None:
        # Match complex64 division in the original signal processing pipeline.
        scale = norm["input_rms_by_dataset"][domain]
        complex_iq = np.empty((len(values), 2048, 64), dtype=np.complex64)
        complex_iq.real, complex_iq.imag = values[:, 0], values[:, 1]
        complex_iq /= np.float32(scale)
        values = np.stack((complex_iq.real, complex_iq.imag), axis=1)
    if not np.isfinite(values).all():
        raise ValueError("IQ must be finite")
    return values


def physical_maps(predictions, normalization):
    """Convert normalized [N, property, x, z] maps to m/s and dB/cm at 5 MHz."""
    mean = np.asarray(normalization["target_mean"], np.float32)[None, :, None, None]
    std = np.asarray(normalization["target_std"], np.float32)[None, :, None, None]
    return predictions * std + mean


@torch.inference_mode()
def predict(iq, experiment, *, domain=None, normalized=False, device="cpu",
            batch_size=1, root=None, checkpoint=None):
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    root = project_root(root)
    norm = read_json(root / "configs/normalization.json")
    iq = np.asarray(iq)
    if iq.ndim == (2 if np.iscomplexobj(iq) else 3):
        iq = iq[None]
    if iq.ndim < 3 or len(iq) == 0:
        raise ValueError("Missing IQ frames")
    model = None
    result = []
    for start in range(0, len(iq), batch_size):
        values = prepare_iq(iq[start:start + batch_size], experiment, norm,
                            domain=domain, normalized=normalized)
        if model is None:
            model = load_model(experiment, device, root=root, checkpoint=checkpoint)
        x = torch.from_numpy(np.require(values, requirements=["C", "W"])).to(device)
        use_bf16 = x.is_cuda and experiment == "simulation" and torch.cuda.is_bf16_supported()
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            result.append(model(x).float().cpu().numpy())
    return physical_maps(np.concatenate(result), norm)
