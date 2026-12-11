# Phase-Coherence Engine

**Status:** Implemented analysis / validation milestone. Reconstruction helpers are opt-in and experimental.

## Why this exists

HarmoniaCodec’s NumPy path transforms each frame with a magnitude-only STFT
(`log1p(|rfft|)` → random projection). Reconstruction builds a real spectrum
from estimated magnitude and runs `irfft` with **zero phase**. Phase
relationships are discarded by design.

This module treats phase coherence as a **measurable engineering property**:

- Circular phase error between reference and processed signals.
- Frame-to-frame continuity (residual after removing median instantaneous-frequency advance).
- Chunk-boundary discontinuities under streaming.
- Group-delay deviation.
- Inter-channel phase difference and magnitude coherence.
- Transient vs sustained region labelling.
- Streaming equivalence (chunked vs whole-file pass-through).

It does **not** claim that the current codec preserves phase. Measurements
show the loss; any future reconstruction improvement must prove benefit with
the same metrics.

## Architecture alignment

| Layer | Responsibility |
|-------|----------------|
| Whisper (optional, external) | Speech recognition, timestamps, linguistic alignment — **not** waveform phase |
| HarmoniaCodec | Latent representation, RVQ, frame alignment, magnitude path |
| **Phase-coherence engine** | Phase tracking, continuity, stereo coherence, boundary metrics, optional research reconstruction |
| Synthesis / runtime | Playback, Unreal handoff (out of scope here) |

## Defaults (match HarmoniaCodec)

- `n_fft = 1024`
- `hop = 256`
- Hann window
- Framing: no centering; partial final frames zero-padded for analysis

## Public API

```python
from harmonia_phase import (
    PhaseCoherenceEngine,
    PhaseAnalyzer,
    PhaseMetrics,
    PhaseState,
    StreamingPhaseProcessor,
    StereoCoherenceAnalyzer,
    TransientPhaseAnalyzer,
)

engine = PhaseCoherenceEngine()                    # analysis only
metrics = engine.analyze(reference, processed)     # PhaseMetrics
print(metrics.to_dict())

# Streaming
outs, mets = engine.process_stream(chunks)

# Opt-in reconstruction research
engine_r = PhaseCoherenceEngine(enable_reconstruction=True)
y = engine_r.griffin_lim(magnitude, n_iter=32, n_samples=N)
```

## Metrics (machine-readable)

| Metric | Unit / range | Notes |
|--------|--------------|-------|
| `wrapped_phase_error_mean` | rad | Mean abs circular phase difference |
| `wrapped_phase_error_rms` | rad | RMS circular phase difference |
| `phase_continuity_error` | rad | Residual frame-to-frame jump after median IF removal |
| `boundary_phase_error` | rad | Jump across chunk boundaries |
| `group_delay_deviation` | samples | Mean abs group-delay difference |
| `inter_channel_phase_diff` | rad | Mean abs inter-channel phase difference |
| `inter_channel_coherence` | [0, 1] | Magnitude-squared coherence (energy-masked) |
| `magnitude_reconstruction_error` | relative L2 | Separates magnitude loss from phase loss |
| `transient_alignment_error` | samples | Envelope peak lag |
| `streaming_equivalence_error` | relative L2 | Chunked vs whole-file identity (pass-through) |

Low-energy bins are masked relative to spectral peak so pure tones are not
dominated by numerical noise in empty bins.

## Streaming policy

1. **Continuous adjacent chunks** — phase history and overlap state carried forward.
2. **Detected discontinuity** (boundary phase error above threshold) — flagged in `PhaseState.discontinuity_flags`; history still updated so subsequent metrics remain defined.
3. **Explicit `reset()`** — clears all state; next chunk has no boundary reference.
4. **`flush()`** — returns any residual overlap buffer and clears it.

Streaming processing never requires the entire file in memory.

## Transient handling

`TransientPhaseAnalyzer` labels frames: silence / sustained / transient / mixed
via energy and spectral flux. Defaults do **not** modify codec output. Phase
locking or smoothing across attacks is intentionally **not** applied by default
(would smear transients).

## Whisper boundary

Whisper (or whisper.cpp) may supply timestamped segments as **optional alignment
metadata**. It is not a phase reference. No automatic model download, no cloud
requirement, no telemetry in this module. Integration is left as a future
optional adapter; the phase engine operates solely on waveforms and complex
spectra.

## Compatibility

- Existing `harmonia.py` encode/decode, selftest, modes, and random-weight
  behaviour are unchanged.
- Phase features are additive. Reconstruction APIs raise unless
  `enable_reconstruction=True`.
- No changes to codebook structures, latent dimensions, or serialization.

## Tests

```bash
python harmonia_phase.py           # built-in selftest
python test_phase_coherence.py     # 29 deterministic checks
```

Coverage includes pure sines, dual tones, chirps, impulses, transients,
silence, stereo in-phase / phase-offset / delayed, irregular chunk sizes,
reset/flush, group delay, codec regression (existing path untouched), and
opt-in Griffin-Lim.

## Known limitations

- The NumPy codec path remains magnitude-only; phase metrics quantify that gap.
- Griffin-Lim is a research helper, not production reconstruction.
- No trained neural phase model is shipped.
- Whisper backend is not wired in this milestone (documented boundary only).
- Multichannel beyond stereo is structurally supported but not exhaustively tested.

## Provenance

Implements the Phase-Coherence Engine milestone described against the canonical
`ljrseals-dev/HarmoniaCodec` architecture notes (wiki: “What HarmoniaCodec does”,
“The three portable hunks”). Phase coherence is treated as a first-class,
measurable property — not a post-processing claim.
