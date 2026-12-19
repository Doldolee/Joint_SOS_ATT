"""RF and IQ processing for single-plane-wave input."""

from fractions import Fraction
import numpy as np
from scipy.fft import rfft, irfft, next_fast_len
from scipy.signal import butter, sosfiltfilt, resample_poly


def _grid_neighbors(source, target, side, error):
    source = np.asarray(source, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    if np.any(np.diff(source) <= 0) or target.min() < source[0] or target.max() > source[-1]:
        raise ValueError(error)
    hi = np.clip(np.searchsorted(source, target, side=side), 1, len(source) - 1)
    return source, target, hi - 1, hi


def receiver_weights(source_mm, target_mm):
    source, target, lo, hi = _grid_neighbors(
        source_mm, target_mm, "right", "Receiver interpolation outside observed aperture"
    )
    w = (target - source[lo]) / (source[hi] - source[lo])
    return lo, hi, w


def delay_sum(fmc, fs_hz, tx_mm, angles_deg, speed=1540.0, workers=1):
    """[rx,tx,t] RF -> [angle,rx,t], mean over all TX, signed centered delays.

    Positive angle means propagation toward +x: tau_e=x_e*sin(theta)/c.
    Zero padding on BOTH ends avoids circular time wrap. RF is delayed before
    demodulation, so the carrier phase follows the same fractional delay.
    """
    a = np.asarray(fmc, dtype=np.float32)
    if a.ndim != 3 or a.shape[1] != len(tx_mm) or not np.isfinite(a).all():
        raise ValueError("Finite [rx,tx,time] RF required")
    tau = np.sin(np.deg2rad(angles_deg))[:, None] * np.asarray(tx_mm)[None, :] * 1e-3 / speed
    guard = int(np.ceil(np.max(np.abs(tau)) * fs_hz)) + 128
    nfft = next_fast_len(a.shape[-1] + 2 * guard)
    # Raw FMC has strong direct arrivals and much weaker late echoes. Double
    # precision accumulation prevents strong early RF leaking FFT roundoff into
    # weak late RF, which the fixed TGC would then amplify.
    padded = np.zeros((*a.shape[:2], nfft), dtype=np.float64)
    padded[..., guard : guard + a.shape[-1]] = a
    spectrum = rfft(padded, axis=-1, workers=workers)
    freq = np.fft.rfftfreq(nfft, 1.0 / fs_hz)
    phase = np.exp(-2j * np.pi * tau[..., None] * freq) / a.shape[1]
    # Separate angle loop avoids an RX*TX*angle*time temporary.
    merged = np.stack([np.sum(spectrum * w[None], axis=1) for w in phase])
    result = irfft(merged, n=nfft, axis=-1, workers=workers)[..., guard : guard + a.shape[-1]]
    return np.ascontiguousarray(result, dtype=np.float32)


def resample_rf(a, source_fs, target_fs=40e6):
    ratio = Fraction(float(target_fs / source_fs)).limit_denominator(10000)
    if abs(ratio.numerator / ratio.denominator - target_fs / source_fs) > 1e-9:
        raise ValueError("Cannot represent sample-rate ratio accurately")
    if ratio.numerator == ratio.denominator:
        return np.asarray(a, dtype=np.float32)
    return resample_poly(a, ratio.numerator, ratio.denominator, axis=-1).astype(np.float32)


def rf_to_iq(rf, center_hz, start_sample=42, fs_hz=40e6, lowpass_hz=5e6):
    """[...,rx,2048] raw RF -> [...,time,rx] complex64, Feigin DSP.

    Carrier time is absolute (crop start included); gain is the same fixed TGC
    in both domains. Native QUASOS carriers are recorded, not forced to 5MHz.
    """
    a = np.asarray(rf, dtype=np.float32)
    if a.shape[-1] != 2048 or not np.isfinite(a).all():
        raise ValueError("Finite 2048-sample RF crop required")
    gained = a.copy()
    gained *= 10.0 ** np.linspace(0, 1.8, 2048, dtype=np.float64)
    phase = np.exp(-2j * np.pi * center_hz * (start_sample + np.arange(2048)) / fs_hz)
    mixed = 2 * gained * phase
    filtered = sosfiltfilt(butter(5, lowpass_hz, fs=fs_hz, output="sos"), mixed, axis=-1)
    return np.ascontiguousarray(np.swapaxes(filtered, -1, -2), dtype=np.complex64)


def quasos_rf_to_iq(rf, center_hz):
    # A 5MHz LPF at a 2.5MHz carrier would pass much of the -2fc image.
    # The IQ-JEPA lowpass-at-carrier convention rejects that image while
    # retaining the native probe's narrower baseband bandwidth.
    return rf_to_iq(rf, center_hz, lowpass_hz=min(5e6, center_hz))


def attenuation_5mhz(slope_at_ref, f_ref_mhz, power):
    return np.asarray(slope_at_ref, dtype=np.float64) * f_ref_mhz * (5.0 / f_ref_mhz) ** power


def nearest_indices(source, target):
    source, target, lo, hi = _grid_neighbors(source, target, "left", "Target grid outside GT support")
    return np.where(target - source[lo] <= source[hi] - target, lo, hi)

def rat_liver_iq(rf, rx_mm, t0_s, fs_hz=31.25e6, center_hz=7.8e6):
    """Align synthesized 0-degree plane waves [frame,time,rx] to the model grid.

    Supply receiver positions in mm and the corrected absolute time at sample
    zero in seconds. Pass the returned complex IQ directly to rat_liver prediction.
    """
    rf = np.asarray(rf)
    rx = np.asarray(rx_mm, dtype=np.float64)
    if (rf.ndim != 3 or not all(rf.shape) or rx.shape != (rf.shape[2],)
            or not np.isrealobj(rf) or not np.isfinite(rf).all() or not np.isfinite(rx).all()):
        raise ValueError("Expected real [frames,time,rx] RF and matching receiver positions")
    if not np.isfinite(t0_s) or not 0 < fs_hz or not 0 < center_hz:
        raise ValueError("Invalid acquisition timing")
    receivers = np.linspace(-9.26470551348757, 9.26470551348757, 64)
    lo, hi, w = receiver_weights(rx, receivers)
    aligned = (rf[:, :, lo] * (1 - w) + rf[:, :, hi] * w).astype(np.float32)
    resampled = resample_rf(aligned.transpose(0, 2, 1), fs_hz).transpose(0, 2, 1)

    # Sample positions can be fractional after correcting the transmit time.
    q = ((42 + np.arange(2048)) / 40e6 - t0_s) * 40e6
    indices = np.floor(q).astype(int)[:, None] + np.arange(-32, 33)[None]
    weights = np.sinc(q[:, None] - indices) * np.kaiser(65, 8.6)[None]
    weights /= weights.sum(axis=1, keepdims=True)
    weights *= (indices >= 0) & (indices < resampled.shape[1])
    indices = np.clip(indices, 0, resampled.shape[1] - 1)
    crop = np.empty((len(rf), 2048, 64), np.float32)
    for frame in range(len(rf)):
        crop[frame] = np.einsum("nt,ntr->nr", weights.astype(np.float32),
                                resampled[frame, indices], optimize=True)
    return rf_to_iq(crop.transpose(0, 2, 1), center_hz, lowpass_hz=min(5e6, center_hz))
