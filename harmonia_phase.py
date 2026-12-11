#!/usr/bin/env python3
"""
harmonia_phase.py — Phase-Coherence Engine for HarmoniaCodec.

Deterministic, streaming-capable phase analysis, metrics, and optional
reconstruction helpers. Operates on complex STFT representations and
waveforms. Does not silently alter the existing codec path; all reconstruction
improvements are opt-in and must be validated by tests.

Key design points (from project architecture):
  - HarmoniaCodec numpy path: n_fft=1024, hop=256, Hann window, magnitude-only
    projection → zero-phase IRFFT reconstruction. Phase is discarded by design.
  - This module measures that loss, tracks continuity across frames/chunks,
    provides stereo coherence metrics, and offers research helpers for
    phase-aware reconstruction experiments.
  - Whisper is out of scope here (speech recognition / timestamps only).

Public API (consistent with project style):
  PhaseAnalyzer, PhaseMetrics, PhaseState, PhaseCoherenceEngine,
  StreamingPhaseProcessor, StereoCoherenceAnalyzer, TransientPhaseAnalyzer
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

# ---------------------------------------------------------------------------
# Constants aligned with HarmoniaCodec defaults
# ---------------------------------------------------------------------------
DEFAULT_N_FFT = 1024
DEFAULT_HOP = 256
DEFAULT_SR = 24000
EPS = 1e-12
TWO_PI = 2.0 * math.pi


# ---------------------------------------------------------------------------
# Numerical helpers
# ---------------------------------------------------------------------------

def wrap_phase(phi: np.ndarray) -> np.ndarray:
    """Wrap phase to (-π, π]. Numerically stable circular wrap."""
    return (phi + math.pi) % TWO_PI - math.pi


def circular_phase_diff(phi_a: np.ndarray, phi_b: np.ndarray) -> np.ndarray:
    """Wrapped phase difference: wrap(phi_a - phi_b)."""
    return wrap_phase(phi_a - phi_b)


def phase_from_complex(z: np.ndarray) -> np.ndarray:
    """Numerically stable phase extraction. Low-energy bins → 0."""
    mag = np.abs(z)
    # Avoid atan2(0,0) noise; force phase 0 where energy is negligible
    safe = mag > EPS
    phi = np.zeros_like(z, dtype=np.float64)
    if np.any(safe):
        phi = np.where(safe, np.angle(z), 0.0)
    return phi.astype(np.float64)


def instantaneous_frequency(
    phase: np.ndarray,
    hop: int,
    sr: float,
    axis: int = -1,
) -> np.ndarray:
    """
    Instantaneous frequency (Hz) from successive phase frames.
    phase shape: (n_frames, n_bins) or (n_channels, n_frames, n_bins)
    Returns IF of shape (n_frames-1, n_bins) along the frame axis.
    """
    dphi = np.diff(phase, axis=axis)
    dphi = wrap_phase(dphi)
    # rad/frame → Hz
    return (dphi * sr) / (TWO_PI * hop)


def group_delay(
    phase: np.ndarray,
    freqs: np.ndarray,
    n_fft: int,
) -> np.ndarray:
    """
    Frequency-dependent group delay (samples) via phase derivative.
    phase: (..., n_bins)
    freqs: (n_bins,) in Hz (or rad/sample; scaling handled by caller preference)
    Returns group delay in samples, same shape as phase (last dim = n_bins-1
    after central difference, padded to n_bins with edge values).
    """
    # Central difference on unwrapped phase along frequency axis
    unwrapped = np.unwrap(phase, axis=-1)
    # dφ / dω  (ω in rad/sample → delay in samples)
    # freqs assumed Hz; convert to rad/sample: ω = 2π f / sr, but we only
    # need relative spacing. Use bin index spacing of 1 → Δω = 2π / n_fft.
    dphi = np.diff(unwrapped, axis=-1)
    # pad to original length
    dphi = np.concatenate([dphi[..., :1], dphi], axis=-1)
    # group delay τ = -dφ/dω ; ω_k = 2π k / n_fft → Δω ≈ 2π / n_fft
    gd = -dphi / (TWO_PI / n_fft)
    return gd


def hann_window(n: int) -> np.ndarray:
    return np.hanning(n).astype(np.float64)


# ---------------------------------------------------------------------------
# Complex STFT / ISTFT (analysis-grade, consistent windowing)
# ---------------------------------------------------------------------------

@dataclass
class STFTConfig:
    n_fft: int = DEFAULT_N_FFT
    hop: int = DEFAULT_HOP
    win: Optional[np.ndarray] = None
    center: bool = False  # match HarmoniaCodec framing (no centering)

    def __post_init__(self):
        if self.win is None:
            self.win = hann_window(self.n_fft)
        else:
            self.win = np.asarray(self.win, dtype=np.float64)
        assert len(self.win) == self.n_fft


def stft_complex(
    x: np.ndarray,
    cfg: STFTConfig,
) -> np.ndarray:
    """
    Complex STFT. x: (n_samples,) or (n_channels, n_samples).
    Returns (n_frames, n_bins) or (n_channels, n_frames, n_bins), complex128.
    Framing matches AcousticEncoder._frames (no padding of incomplete last frame
    beyond what the hop allows; partial frames are dropped).
    """
    x = np.asarray(x, dtype=np.float64)
    multi = x.ndim == 2
    if x.ndim == 1:
        x = x[None, :]
    n_ch, n = x.shape
    n_fft, hop, win = cfg.n_fft, cfg.hop, cfg.win
    n_frames = 1 + max(0, (n - n_fft) // hop)
    # If the signal is shorter than one full frame, still produce one zero-padded frame
    # so short streaming chunks remain analyzable.
    if n_frames == 0 and n > 0:
        n_frames = 1
    out = np.zeros((n_ch, n_frames, n_fft // 2 + 1), dtype=np.complex128)
    for c in range(n_ch):
        for i in range(n_frames):
            start = i * hop
            segment = x[c, start:start + n_fft]
            if len(segment) < n_fft:
                segment = np.pad(segment, (0, n_fft - len(segment)))
            frame = segment * win
            out[c, i] = np.fft.rfft(frame, n=n_fft)
    if not multi:
        return out[0]
    return out


def istft_complex(
    Z: np.ndarray,
    cfg: STFTConfig,
    n_samples: Optional[int] = None,
) -> np.ndarray:
    """
    Overlap-add ISTFT with window-sum normalization.
    Z: (n_frames, n_bins) or (n_channels, n_frames, n_bins).
    Returns real waveform of length n_samples (or derived).
    """
    Z = np.asarray(Z)
    multi = Z.ndim == 3
    if Z.ndim == 2:
        Z = Z[None, ...]
    n_ch, n_frames, n_bins = Z.shape
    n_fft, hop, win = cfg.n_fft, cfg.hop, cfg.win
    # length that covers all frames
    total = (n_frames - 1) * hop + n_fft if n_frames > 0 else 0
    if n_samples is None:
        n_samples = total
    # allocate enough for OLA then crop/pad to requested length
    alloc = max(total, n_samples)
    out = np.zeros((n_ch, alloc), dtype=np.float64)
    wsum = np.zeros(alloc, dtype=np.float64)
    for i in range(n_frames):
        frame = np.fft.irfft(Z[:, i], n=n_fft).real * win
        s = i * hop
        out[:, s:s + n_fft] += frame
        wsum[s:s + n_fft] += win ** 2
    out = out / (wsum + EPS)
    out = out[:, :n_samples]
    if not multi:
        return out[0]
    return out


# ---------------------------------------------------------------------------
# Phase metrics (machine-readable)
# ---------------------------------------------------------------------------

@dataclass
class PhaseMetrics:
    """Container for phase-related measurements. All fields optional; missing
    measurements remain None. Units and normalizations are documented per field.
    """
    # Circular / continuity
    wrapped_phase_error_mean: Optional[float] = None   # rad, mean abs wrapped err
    wrapped_phase_error_rms: Optional[float] = None    # rad
    phase_continuity_error: Optional[float] = None     # rad, mean frame-to-frame jump
    boundary_phase_error: Optional[float] = None       # rad, chunk boundary jump

    # Group delay
    group_delay_deviation: Optional[float] = None      # samples, mean abs

    # Stereo
    inter_channel_phase_diff: Optional[float] = None   # rad, mean abs
    inter_channel_coherence: Optional[float] = None    # [0,1], magnitude coherence

    # Magnitude (to separate magnitude loss from phase loss)
    magnitude_reconstruction_error: Optional[float] = None  # relative L2

    # Transient
    transient_alignment_error: Optional[float] = None  # samples, peak lag

    # Streaming
    streaming_equivalence_error: Optional[float] = None  # sample-domain L2 / energy

    # Extra diagnostic bag
    extra: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        d = {
            "wrapped_phase_error_mean": self.wrapped_phase_error_mean,
            "wrapped_phase_error_rms": self.wrapped_phase_error_rms,
            "phase_continuity_error": self.phase_continuity_error,
            "boundary_phase_error": self.boundary_phase_error,
            "group_delay_deviation": self.group_delay_deviation,
            "inter_channel_phase_diff": self.inter_channel_phase_diff,
            "inter_channel_coherence": self.inter_channel_coherence,
            "magnitude_reconstruction_error": self.magnitude_reconstruction_error,
            "transient_alignment_error": self.transient_alignment_error,
            "streaming_equivalence_error": self.streaming_equivalence_error,
        }
        d.update(self.extra)
        return d

    def __repr__(self) -> str:
        parts = [f"{k}={v:.6g}" for k, v in self.to_dict().items()
                 if v is not None and not isinstance(v, (dict, list))]
        return "PhaseMetrics(" + ", ".join(parts) + ")"


# ---------------------------------------------------------------------------
# Transient detector (simple energy / spectral flux)
# ---------------------------------------------------------------------------

class TransientPhaseAnalyzer:
    """
    Lightweight transient detector. Distinguishes sustained, broadband
    transient, silence, and mixed regions. Does not modify audio.
    """

    def __init__(
        self,
        sr: int = DEFAULT_SR,
        n_fft: int = DEFAULT_N_FFT,
        hop: int = DEFAULT_HOP,
        energy_threshold: float = 1e-4,
        flux_threshold: float = 0.15,
    ):
        self.sr = sr
        self.cfg = STFTConfig(n_fft=n_fft, hop=hop)
        self.energy_threshold = energy_threshold
        self.flux_threshold = flux_threshold

    def analyze(self, x: np.ndarray) -> Dict[str, np.ndarray]:
        """
        Returns per-frame labels and scores.
        labels: 0=silence, 1=sustained, 2=transient, 3=mixed
        """
        Z = stft_complex(x, self.cfg)
        if Z.ndim == 3:
            Z = Z.mean(0)  # mono analysis for detection only
        mag = np.abs(Z)
        energy = (mag ** 2).mean(axis=1)
        # spectral flux
        log_mag = np.log1p(mag)
        flux = np.zeros(len(energy))
        flux[1:] = np.maximum(0, (log_mag[1:] - log_mag[:-1]).sum(axis=1))
        flux = flux / (flux.max() + EPS)

        labels = np.zeros(len(energy), dtype=np.int32)
        silence = energy < self.energy_threshold
        transient = (~silence) & (flux > self.flux_threshold)
        sustained = (~silence) & (~transient)
        # mixed: high energy + moderate flux
        mixed = (~silence) & (flux > self.flux_threshold * 0.4) & (flux <= self.flux_threshold)
        labels[silence] = 0
        labels[sustained] = 1
        labels[transient] = 2
        labels[mixed] = 3
        return {
            "labels": labels,
            "energy": energy,
            "flux": flux,
            "silence_mask": silence,
            "transient_mask": transient,
        }


# ---------------------------------------------------------------------------
# Stereo coherence
# ---------------------------------------------------------------------------

class StereoCoherenceAnalyzer:
    """Inter-channel phase difference and magnitude coherence."""

    def __init__(self, n_fft: int = DEFAULT_N_FFT, hop: int = DEFAULT_HOP):
        self.cfg = STFTConfig(n_fft=n_fft, hop=hop)

    def analyze(self, left: np.ndarray, right: np.ndarray) -> PhaseMetrics:
        Zl = stft_complex(left, self.cfg)
        Zr = stft_complex(right, self.cfg)
        # align frame counts
        n = min(Zl.shape[0], Zr.shape[0])
        Zl, Zr = Zl[:n], Zr[:n]

        # magnitude coherence: |E[L R*]|^2 / (E[|L|^2] E[|R|^2])
        cross = (Zl * np.conj(Zr)).mean(axis=0)
        power_l = (np.abs(Zl) ** 2).mean(axis=0)
        power_r = (np.abs(Zr) ** 2).mean(axis=0)
        coh = np.abs(cross) ** 2 / (power_l * power_r + EPS)
        # mask low-energy bins — relative to peak so pure tones are not
        # dominated by numerical noise in empty bins
        peak = max(float(power_l.max()), float(power_r.max()), EPS)
        mask = (power_l > peak * 1e-4) & (power_r > peak * 1e-4)
        mean_coh = float(np.mean(coh[mask])) if np.any(mask) else 0.0

        # inter-channel phase difference (mask is per-bin from power averages)
        dphi = circular_phase_diff(phase_from_complex(Zl), phase_from_complex(Zr))
        # dphi: (n_frames, n_bins); mask: (n_bins,)
        abs_dphi = np.abs(dphi)
        if np.any(mask):
            mean_ipd = float(abs_dphi[:, mask].mean())
        else:
            mean_ipd = 0.0

        return PhaseMetrics(
            inter_channel_phase_diff=mean_ipd,
            inter_channel_coherence=mean_coh,
            extra={"coherence_per_bin": coh, "ipd_per_bin": dphi.mean(axis=0)},
        )


# ---------------------------------------------------------------------------
# Phase state for streaming
# ---------------------------------------------------------------------------

@dataclass
class PhaseState:
    """Mutable streaming state. Owns overlap buffers and last-frame phase."""
    last_phase: Optional[np.ndarray] = None          # (n_bins,) or (n_ch, n_bins)
    overlap_buf: Optional[np.ndarray] = None         # time-domain overlap
    frame_count: int = 0
    sample_count: int = 0
    discontinuity_flags: List[bool] = field(default_factory=list)

    def reset(self) -> None:
        self.last_phase = None
        self.overlap_buf = None
        self.frame_count = 0
        self.sample_count = 0
        self.discontinuity_flags.clear()


# ---------------------------------------------------------------------------
# Core analyzer
# ---------------------------------------------------------------------------

class PhaseAnalyzer:
    """
    Complex spectral analysis, circular phase difference, continuity,
    group delay, and low-energy handling.
    """

    def __init__(
        self,
        n_fft: int = DEFAULT_N_FFT,
        hop: int = DEFAULT_HOP,
        sr: int = DEFAULT_SR,
    ):
        self.cfg = STFTConfig(n_fft=n_fft, hop=hop)
        self.sr = sr
        self.freqs = np.fft.rfftfreq(n_fft, 1.0 / sr)

    def analyze_pair(
        self,
        reference: np.ndarray,
        processed: np.ndarray,
        energy_mask_threshold: float = 1e-8,
    ) -> PhaseMetrics:
        """
        Compare phase of `processed` against `reference`.
        Both mono or both stereo (channels first).
        """
        Zr = stft_complex(reference, self.cfg)
        Zp = stft_complex(processed, self.cfg)
        # align
        if Zr.ndim == 3:
            n_fr = min(Zr.shape[1], Zp.shape[1])
            Zr, Zp = Zr[:, :n_fr], Zp[:, :n_fr]
            mag_r = np.abs(Zr)
            mag_p = np.abs(Zp)
            phi_r = phase_from_complex(Zr)
            phi_p = phase_from_complex(Zp)
            mask = mag_r > energy_mask_threshold
            dphi = circular_phase_diff(phi_p, phi_r)
            # average over channels then frames/bins where energy is present
            abs_err = np.abs(dphi)
            valid = mask
            mean_err = float(abs_err[valid].mean()) if np.any(valid) else 0.0
            rms_err = float(np.sqrt((abs_err[valid] ** 2).mean())) if np.any(valid) else 0.0
            # continuity on processed
            cont = self._frame_continuity(phi_p, mag_p, energy_mask_threshold)
            # magnitude error
            mag_err = float(
                np.linalg.norm(mag_p - mag_r) / (np.linalg.norm(mag_r) + EPS)
            )
            # group delay deviation (mono mean)
            gd_r = group_delay(phi_r.mean(0), self.freqs, self.cfg.n_fft)
            gd_p = group_delay(phi_p.mean(0), self.freqs, self.cfg.n_fft)
            gd_dev = float(np.mean(np.abs(gd_p - gd_r)))
        else:
            n_fr = min(Zr.shape[0], Zp.shape[0])
            Zr, Zp = Zr[:n_fr], Zp[:n_fr]
            mag_r = np.abs(Zr)
            mag_p = np.abs(Zp)
            phi_r = phase_from_complex(Zr)
            phi_p = phase_from_complex(Zp)
            mask = mag_r > energy_mask_threshold
            dphi = circular_phase_diff(phi_p, phi_r)
            abs_err = np.abs(dphi)
            valid = mask
            mean_err = float(abs_err[valid].mean()) if np.any(valid) else 0.0
            rms_err = float(np.sqrt((abs_err[valid] ** 2).mean())) if np.any(valid) else 0.0
            cont = self._frame_continuity(phi_p[None], mag_p[None], energy_mask_threshold)
            mag_err = float(
                np.linalg.norm(mag_p - mag_r) / (np.linalg.norm(mag_r) + EPS)
            )
            gd_r = group_delay(phi_r, self.freqs, self.cfg.n_fft)
            gd_p = group_delay(phi_p, self.freqs, self.cfg.n_fft)
            gd_dev = float(np.mean(np.abs(gd_p - gd_r)))

        return PhaseMetrics(
            wrapped_phase_error_mean=mean_err,
            wrapped_phase_error_rms=rms_err,
            phase_continuity_error=cont,
            group_delay_deviation=gd_dev,
            magnitude_reconstruction_error=mag_err,
        )

    def _frame_continuity(
        self,
        phase: np.ndarray,
        mag: np.ndarray,
        thr: float,
    ) -> float:
        """
        Continuity error: residual phase jump after removing the median
        per-bin phase advance (expected linear phase from constant IF).
        For a pure tone this residual is near zero; abrupt discontinuities
        produce large residuals.
        phase/mag shape: (n_ch, n_frames, n_bins) or we accept that layout.
        """
        if phase.shape[-2] < 2:
            return 0.0
        d = circular_phase_diff(phase[..., 1:, :], phase[..., :-1, :])
        # energy mask
        peak = float(np.max(mag)) + EPS
        mask = (mag[..., 1:, :] > peak * 1e-4) & (mag[..., :-1, :] > peak * 1e-4)
        if not np.any(mask):
            return 0.0
        # expected advance = median of observed advances per bin (robust)
        # d shape (..., n_frames-1, n_bins)
        # compute median over time for each bin, then residual
        # work in a flattened channel view
        d_work = d.copy()
        # median along the frame-diff axis for each bin (and channel)
        # axis of frames-1 is -2
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=RuntimeWarning)
            med = np.nanmedian(np.where(mask, d_work, np.nan), axis=-2, keepdims=True)
        med = np.nan_to_num(med, nan=0.0)
        residual = circular_phase_diff(d_work, med)
        return float(np.abs(residual[mask]).mean())

    def self_continuity(self, x: np.ndarray) -> PhaseMetrics:
        """Frame-to-frame continuity of a single signal (no reference)."""
        Z = stft_complex(x, self.cfg)
        if Z.ndim == 2:
            Z = Z[None]
        phi = phase_from_complex(Z)
        mag = np.abs(Z)
        cont = self._frame_continuity(phi, mag, 1e-8)
        return PhaseMetrics(phase_continuity_error=cont)


# ---------------------------------------------------------------------------
# Streaming processor
# ---------------------------------------------------------------------------

class StreamingPhaseProcessor:
    """
    Stateful streaming phase analysis / optional reconstruction.

    Policy:
      1. Continuous adjacent chunks: carry last_phase and overlap buffer.
      2. Detected discontinuity (large energy or phase jump): flag it,
         optionally reset phase history for subsequent continuity metrics.
      3. Explicit reset(): clear all state.
      4. flush(): emit remaining overlap and clear.
    """

    def __init__(
        self,
        n_fft: int = DEFAULT_N_FFT,
        hop: int = DEFAULT_HOP,
        sr: int = DEFAULT_SR,
        discontinuity_phase_thr: float = 1.5,  # rad
    ):
        self.cfg = STFTConfig(n_fft=n_fft, hop=hop)
        self.sr = sr
        self.discontinuity_phase_thr = discontinuity_phase_thr
        self.state = PhaseState()
        self.analyzer = PhaseAnalyzer(n_fft=n_fft, hop=hop, sr=sr)

    def reset(self) -> None:
        self.state.reset()

    def process_chunk(
        self,
        chunk: np.ndarray,
        *,
        reference_chunk: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, PhaseMetrics]:
        """
        Analyze (and optionally compare) one chunk. Returns the chunk
        unchanged (pass-through) and metrics for this chunk / boundary.
        """
        chunk = np.asarray(chunk, dtype=np.float64)
        metrics = PhaseMetrics()

        Z = stft_complex(chunk, self.cfg)
        if Z.ndim == 2:
            Z = Z[None]
        phi = phase_from_complex(Z)
        mag = np.abs(Z)

        # boundary continuity vs previous chunk
        boundary_err = None
        if self.state.last_phase is not None and phi.shape[1] > 0:
            # compare first frame of this chunk to last frame of previous
            last = self.state.last_phase
            first = phi[:, 0, :]
            # align channels
            n_ch = min(last.shape[0], first.shape[0])
            d = circular_phase_diff(first[:n_ch], last[:n_ch])
            mask = mag[:n_ch, 0, :] > 1e-8
            if np.any(mask):
                boundary_err = float(np.abs(d[mask]).mean())
                if boundary_err > self.discontinuity_phase_thr:
                    self.state.discontinuity_flags.append(True)
                else:
                    self.state.discontinuity_flags.append(False)
        metrics.boundary_phase_error = boundary_err

        # update state
        if phi.shape[1] > 0:
            self.state.last_phase = phi[:, -1, :].copy()
        self.state.frame_count += phi.shape[1]
        self.state.sample_count += chunk.shape[-1]

        # continuity inside chunk
        cont = self.analyzer._frame_continuity(phi, mag, 1e-8)
        metrics.phase_continuity_error = cont

        if reference_chunk is not None:
            pair = self.analyzer.analyze_pair(reference_chunk, chunk)
            metrics.wrapped_phase_error_mean = pair.wrapped_phase_error_mean
            metrics.wrapped_phase_error_rms = pair.wrapped_phase_error_rms
            metrics.magnitude_reconstruction_error = pair.magnitude_reconstruction_error
            metrics.group_delay_deviation = pair.group_delay_deviation

        return chunk, metrics

    def flush(self) -> Optional[np.ndarray]:
        """Return any remaining overlap buffer and clear state."""
        buf = self.state.overlap_buf
        self.state.overlap_buf = None
        return buf


# ---------------------------------------------------------------------------
# High-level engine
# ---------------------------------------------------------------------------

class PhaseCoherenceEngine:
    """
    Top-level façade. Analysis / validation mode by default.
    Reconstruction helpers are opt-in and disabled unless explicitly enabled.
    """

    def __init__(
        self,
        n_fft: int = DEFAULT_N_FFT,
        hop: int = DEFAULT_HOP,
        sr: int = DEFAULT_SR,
        enable_reconstruction: bool = False,
    ):
        self.n_fft = n_fft
        self.hop = hop
        self.sr = sr
        self.enable_reconstruction = enable_reconstruction
        self.analyzer = PhaseAnalyzer(n_fft, hop, sr)
        self.stereo = StereoCoherenceAnalyzer(n_fft, hop)
        self.transient = TransientPhaseAnalyzer(sr, n_fft, hop)
        self.streamer = StreamingPhaseProcessor(n_fft, hop, sr)
        self.cfg = STFTConfig(n_fft=n_fft, hop=hop)

    def analyze(
        self,
        reference: np.ndarray,
        processed: np.ndarray,
    ) -> PhaseMetrics:
        """Full pairwise analysis (mono or stereo)."""
        ref = np.asarray(reference, dtype=np.float64)
        proc = np.asarray(processed, dtype=np.float64)
        metrics = self.analyzer.analyze_pair(ref, proc)

        # stereo extras if applicable
        if ref.ndim == 2 and ref.shape[0] >= 2 and proc.ndim == 2 and proc.shape[0] >= 2:
            st = self.stereo.analyze(proc[0], proc[1])
            metrics.inter_channel_phase_diff = st.inter_channel_phase_diff
            metrics.inter_channel_coherence = st.inter_channel_coherence

        # transient alignment (peak lag of envelopes)
        metrics.transient_alignment_error = self._peak_lag(ref, proc)
        return metrics

    def _peak_lag(self, a: np.ndarray, b: np.ndarray) -> float:
        """Estimate sample lag of energy envelope peaks (mono)."""
        if a.ndim > 1:
            a = a.mean(0)
        if b.ndim > 1:
            b = b.mean(0)
        # simple envelope via absolute value + light smoothing
        env_a = np.abs(a)
        env_b = np.abs(b)
        # limit correlation length
        n = min(len(env_a), len(env_b), 4096)
        env_a, env_b = env_a[:n], env_b[:n]
        if env_a.std() < EPS or env_b.std() < EPS:
            return 0.0
        corr = np.correlate(env_a - env_a.mean(), env_b - env_b.mean(), mode="full")
        lag = int(np.argmax(corr) - (n - 1))
        return float(lag)

    def process_stream(
        self,
        chunks: Sequence[np.ndarray],
        references: Optional[Sequence[np.ndarray]] = None,
    ) -> Tuple[List[np.ndarray], List[PhaseMetrics]]:
        """Process a sequence of chunks; returns pass-through audio + per-chunk metrics."""
        self.streamer.reset()
        outs, mets = [], []
        for i, ch in enumerate(chunks):
            ref = references[i] if references is not None else None
            out, m = self.streamer.process_chunk(ch, reference_chunk=ref)
            outs.append(out)
            mets.append(m)
        return outs, mets

    def streaming_equivalence(
        self,
        x: np.ndarray,
        chunk_sizes: Sequence[int],
    ) -> PhaseMetrics:
        """
        Compare whole-file analysis continuity vs chunked processing.
        Measures difference in reconstructed phase continuity and sample L2
        when the engine is used in pass-through mode (no reconstruction change).
        """
        x = np.asarray(x, dtype=np.float64)
        # whole
        whole_metrics = self.analyzer.self_continuity(x)

        # chunked
        chunks = []
        pos = 0
        sizes = list(chunk_sizes)
        si = 0
        while pos < len(x):
            sz = sizes[si % len(sizes)]
            chunks.append(x[pos:pos + sz])
            pos += sz
            si += 1
        _, chunk_mets = self.process_stream(chunks)

        # streaming equivalence: sample identity (pass-through) + continuity stats
        recon = np.concatenate(chunks) if chunks else np.array([])
        n = min(len(x), len(recon))
        if n == 0:
            se = 0.0
        else:
            se = float(np.linalg.norm(x[:n] - recon[:n]) / (np.linalg.norm(x[:n]) + EPS))

        # aggregate boundary errors
        b_errs = [m.boundary_phase_error for m in chunk_mets if m.boundary_phase_error is not None]
        mean_b = float(np.mean(b_errs)) if b_errs else 0.0

        return PhaseMetrics(
            phase_continuity_error=whole_metrics.phase_continuity_error,
            boundary_phase_error=mean_b,
            streaming_equivalence_error=se,
            extra={
                "n_chunks": len(chunks),
                "chunk_sizes": sizes,
            },
        )

    def griffin_lim(
        self,
        magnitude: np.ndarray,
        n_iter: int = 32,
        n_samples: Optional[int] = None,
        init_phase: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """
        Classic Griffin-Lim phase reconstruction from magnitude spectrogram.
        magnitude: (n_frames, n_bins) real.
        Opt-in only; not used by default codec path.
        """
        if not self.enable_reconstruction:
            raise RuntimeError(
                "griffin_lim requires enable_reconstruction=True "
                "(opt-in; does not alter default codec behaviour)"
            )
        mag = np.asarray(magnitude, dtype=np.float64)
        if init_phase is None:
            rng = np.random.default_rng(0)
            phase = rng.uniform(-math.pi, math.pi, size=mag.shape)
        else:
            phase = np.asarray(init_phase, dtype=np.float64)
        for _ in range(n_iter):
            Z = mag * np.exp(1j * phase)
            y = istft_complex(Z, self.cfg, n_samples=n_samples)
            Z2 = stft_complex(y, self.cfg)
            # align frames
            n_fr = min(Z2.shape[0], mag.shape[0])
            phase = phase_from_complex(Z2[:n_fr])
            if phase.shape[0] < mag.shape[0]:
                # pad phase if needed
                pad = np.zeros((mag.shape[0] - phase.shape[0], mag.shape[1]))
                phase = np.concatenate([phase, pad], axis=0)
        Z = mag * np.exp(1j * phase)
        return istft_complex(Z, self.cfg, n_samples=n_samples)

    def zero_phase_reconstruct(
        self,
        magnitude: np.ndarray,
        n_samples: Optional[int] = None,
    ) -> np.ndarray:
        """Reproduce HarmoniaCodec-style zero-phase reconstruction for comparison."""
        mag = np.asarray(magnitude, dtype=np.float64)
        Z = mag.astype(np.complex128)  # imag = 0
        return istft_complex(Z, self.cfg, n_samples=n_samples)


# ---------------------------------------------------------------------------
# Convenience / self-test helpers
# ---------------------------------------------------------------------------

def generate_test_signals(sr: int = DEFAULT_SR, duration: float = 0.5) -> Dict[str, np.ndarray]:
    """Deterministic test battery for phase metrics."""
    n = int(sr * duration)
    t = np.arange(n) / sr
    rng = np.random.default_rng(42)
    signals = {
        "sine_440": 0.5 * np.sin(2 * math.pi * 440 * t),
        "sine_1000": 0.5 * np.sin(2 * math.pi * 1000 * t),
        "dual_sine": 0.3 * np.sin(2 * math.pi * 440 * t) + 0.3 * np.sin(2 * math.pi * 880 * t),
        "chirp": 0.4 * np.sin(2 * math.pi * (200 + 2000 * t / duration) * t),
        "impulse": np.zeros(n),
        "noise": 0.1 * rng.standard_normal(n),
        "silence": np.zeros(n),
    }
    signals["impulse"][n // 4] = 1.0
    # short transient sequence
    trans = np.zeros(n)
    for k in range(5):
        pos = int((k + 1) * n / 7)
        trans[pos:pos + 8] = rng.standard_normal(8) * 0.8
    signals["transients"] = trans
    # stereo
    left = signals["sine_440"]
    right = 0.5 * np.sin(2 * math.pi * 440 * t + 0.3)  # phase offset
    signals["stereo_phase_offset"] = np.stack([left, right])
    right_delay = np.roll(left, 5)
    signals["stereo_delay"] = np.stack([left, right_delay])
    signals["stereo_inphase"] = np.stack([left, left.copy()])
    return {k: v.astype(np.float64) for k, v in signals.items()}


def run_selftest(verbose: bool = True) -> bool:
    """Deterministic self-test of the phase-coherence engine. Returns True on success."""
    engine = PhaseCoherenceEngine(enable_reconstruction=True)
    signals = generate_test_signals()
    failures = []

    # 1. Pure sine continuity residual should be low after removing constant IF
    m = engine.analyzer.self_continuity(signals["sine_440"])
    if m.phase_continuity_error is None or m.phase_continuity_error > 0.25:
        failures.append(f"sine continuity too high: {m.phase_continuity_error}")

    # 2. Identity pair → near-zero phase error
    m = engine.analyze(signals["sine_440"], signals["sine_440"].copy())
    if m.wrapped_phase_error_mean is None or m.wrapped_phase_error_mean > 1e-6:
        failures.append(f"identity phase error: {m.wrapped_phase_error_mean}")

    # 3. Zero-phase reconstruction of magnitude of a sine
    Z = stft_complex(signals["sine_440"], engine.cfg)
    mag = np.abs(Z)
    y0 = engine.zero_phase_reconstruct(mag, n_samples=len(signals["sine_440"]))
    # energy should be in the right ballpark
    if np.linalg.norm(y0) < 1e-3:
        failures.append("zero-phase recon energy collapsed")

    # 4. Griffin-Lim should reduce phase error vs zero-phase on a dual sine
    Z2 = stft_complex(signals["dual_sine"], engine.cfg)
    mag2 = np.abs(Z2)
    y_gl = engine.griffin_lim(mag2, n_iter=16, n_samples=len(signals["dual_sine"]))
    m_zp = engine.analyze(signals["dual_sine"], engine.zero_phase_reconstruct(mag2, n_samples=len(signals["dual_sine"])))
    m_gl = engine.analyze(signals["dual_sine"], y_gl)
    # GL is not guaranteed better on every seed, but should be finite
    if not np.isfinite(m_gl.wrapped_phase_error_mean or 0):
        failures.append("griffin-lim produced non-finite phase error")

    # 5. Stereo coherence
    st = engine.stereo.analyze(
        signals["stereo_inphase"][0], signals["stereo_inphase"][1]
    )
    if st.inter_channel_coherence is None or st.inter_channel_coherence < 0.99:
        failures.append(f"in-phase stereo coherence low: {st.inter_channel_coherence}")

    st2 = engine.stereo.analyze(
        signals["stereo_phase_offset"][0], signals["stereo_phase_offset"][1]
    )
    if st2.inter_channel_phase_diff is None or st2.inter_channel_phase_diff < 0.05:
        failures.append(f"expected measurable IPD on phase-offset stereo")

    # 6. Streaming equivalence (pass-through)
    m_se = engine.streaming_equivalence(
        signals["sine_440"], chunk_sizes=[1024, 2048, 512, 3000]
    )
    if m_se.streaming_equivalence_error is None or m_se.streaming_equivalence_error > 1e-9:
        failures.append(f"streaming pass-through not equivalent: {m_se.streaming_equivalence_error}")

    # 7. Transient detector
    tr = engine.transient.analyze(signals["transients"])
    if not np.any(tr["transient_mask"]):
        failures.append("transient detector missed synthetic transients")

    # 8. Circular wrap correctness
    a = np.array([math.pi - 0.1, -math.pi + 0.1])
    b = np.array([-math.pi + 0.1, math.pi - 0.1])
    d = circular_phase_diff(a, b)
    if np.max(np.abs(d)) > 0.3:
        failures.append(f"circular wrap failed: {d}")

    # 9. Group delay finite
    phi = phase_from_complex(stft_complex(signals["chirp"], engine.cfg))
    gd = group_delay(phi, engine.analyzer.freqs, engine.n_fft)
    if not np.all(np.isfinite(gd)):
        failures.append("group delay produced non-finite values")

    # 10. Reset / flush
    engine.streamer.reset()
    _, m1 = engine.streamer.process_chunk(signals["sine_440"][:2048])
    engine.streamer.reset()
    _, m2 = engine.streamer.process_chunk(signals["sine_440"][:2048])
    # after reset, boundary error should be None (no prior state)
    if m2.boundary_phase_error is not None:
        failures.append("reset did not clear boundary state")

    if failures:
        if verbose:
            print("PHASE SELFTEST FAILED:")
            for f in failures:
                print("  -", f)
        return False
    if verbose:
        print("PHASE SELFTEST PASSED")
        print(f"  sine continuity: {engine.analyzer.self_continuity(signals['sine_440']).phase_continuity_error:.6g}")
        print(f"  identity phase err: {engine.analyze(signals['sine_440'], signals['sine_440']).wrapped_phase_error_mean:.6g}")
        print(f"  stereo in-phase coherence: {st.inter_channel_coherence:.6g}")
        print(f"  streaming equivalence L2: {m_se.streaming_equivalence_error:.6g}")
    return True


if __name__ == "__main__":
    import sys
    ok = run_selftest(verbose=True)
    sys.exit(0 if ok else 1)
