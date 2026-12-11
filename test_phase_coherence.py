#!/usr/bin/env python3
"""
Deterministic tests for the HarmoniaCodec Phase-Coherence Engine.

Every test has a defined expected result and tolerance.
Regression: existing codec behaviour is unchanged when phase features are disabled
(the phase module is analysis-only by default).
"""
from __future__ import annotations

import math
import sys
import traceback
from typing import Callable, List, Tuple

import numpy as np

from harmonia_phase import (
    PhaseAnalyzer,
    PhaseCoherenceEngine,
    PhaseMetrics,
    PhaseState,
    StreamingPhaseProcessor,
    StereoCoherenceAnalyzer,
    TransientPhaseAnalyzer,
    circular_phase_diff,
    generate_test_signals,
    group_delay,
    phase_from_complex,
    stft_complex,
    wrap_phase,
    DEFAULT_N_FFT,
    DEFAULT_HOP,
    DEFAULT_SR,
)


TOL_STRICT = 1e-9
TOL_LOOSE = 1e-5
TOL_PHASE = 0.25  # rad for continuity on clean tones


class TestRunner:
    def __init__(self):
        self.passed = 0
        self.failed = 0
        self.errors: List[str] = []

    def check(self, name: str, cond: bool, detail: str = ""):
        if cond:
            self.passed += 1
            print(f"  PASS  {name}")
        else:
            self.failed += 1
            msg = f"  FAIL  {name}" + (f" — {detail}" if detail else "")
            print(msg)
            self.errors.append(msg)

    def run(self, name: str, fn: Callable):
        try:
            fn(self)
        except Exception as e:
            self.failed += 1
            tb = traceback.format_exc()
            msg = f"  ERROR {name}: {e}\n{tb}"
            print(msg)
            self.errors.append(msg)


def test_wrap_phase(r: TestRunner):
    r.check("wrap zero", abs(wrap_phase(np.array([0.0]))[0]) < TOL_STRICT)
    r.check("wrap pi", abs(wrap_phase(np.array([math.pi]))[0] - math.pi) < TOL_STRICT or
            abs(wrap_phase(np.array([math.pi]))[0] + math.pi) < TOL_STRICT)
    # +π + ε → near -π
    v = wrap_phase(np.array([math.pi + 0.1]))[0]
    r.check("wrap past pi", abs(v + math.pi - 0.1) < 1e-6 or abs(v - (-math.pi + 0.1)) < 1e-6)
    # circular diff across boundary
    a = np.array([math.pi - 0.05])
    b = np.array([-math.pi + 0.05])
    d = circular_phase_diff(a, b)[0]
    r.check("circular boundary", abs(d) < 0.15, f"got {d}")


def test_pure_sines(r: TestRunner):
    eng = PhaseCoherenceEngine()
    sigs = generate_test_signals(duration=0.4)
    for name in ("sine_440", "sine_1000"):
        m = eng.analyzer.self_continuity(sigs[name])
        r.check(
            f"continuity {name}",
            m.phase_continuity_error is not None and m.phase_continuity_error < TOL_PHASE,
            f"got {m.phase_continuity_error}",
        )
        # identity
        m2 = eng.analyze(sigs[name], sigs[name].copy())
        r.check(
            f"identity phase {name}",
            m2.wrapped_phase_error_mean is not None and m2.wrapped_phase_error_mean < 1e-8,
            f"got {m2.wrapped_phase_error_mean}",
        )


def test_dual_sine_and_chirp(r: TestRunner):
    eng = PhaseCoherenceEngine()
    sigs = generate_test_signals(duration=0.4)
    m = eng.analyzer.self_continuity(sigs["dual_sine"])
    r.check("dual_sine continuity finite", m.phase_continuity_error is not None and np.isfinite(m.phase_continuity_error))
    m2 = eng.analyzer.self_continuity(sigs["chirp"])
    r.check("chirp continuity finite", m2.phase_continuity_error is not None and np.isfinite(m2.phase_continuity_error))


def test_impulse_and_transients(r: TestRunner):
    eng = PhaseCoherenceEngine()
    sigs = generate_test_signals(duration=0.5)
    tr = eng.transient.analyze(sigs["impulse"])
    r.check("impulse has energy frame", np.any(tr["energy"] > 1e-6))
    tr2 = eng.transient.analyze(sigs["transients"])
    r.check("transients detected", np.any(tr2["transient_mask"]))
    tr3 = eng.transient.analyze(sigs["silence"])
    r.check("silence labelled silence", np.all(tr3["labels"] == 0) or np.all(tr3["silence_mask"]))


def test_stereo(r: TestRunner):
    eng = PhaseCoherenceEngine()
    sigs = generate_test_signals(duration=0.4)
    st = eng.stereo.analyze(sigs["stereo_inphase"][0], sigs["stereo_inphase"][1])
    r.check(
        "in-phase coherence ~1",
        st.inter_channel_coherence is not None and st.inter_channel_coherence > 0.99,
        f"got {st.inter_channel_coherence}",
    )
    st2 = eng.stereo.analyze(sigs["stereo_phase_offset"][0], sigs["stereo_phase_offset"][1])
    r.check(
        "phase-offset IPD measurable",
        st2.inter_channel_phase_diff is not None and st2.inter_channel_phase_diff > 0.05,
        f"got {st2.inter_channel_phase_diff}",
    )
    st3 = eng.stereo.analyze(sigs["stereo_delay"][0], sigs["stereo_delay"][1])
    r.check(
        "delay IPD measurable",
        st3.inter_channel_phase_diff is not None and st3.inter_channel_phase_diff > 0.01,
        f"got {st3.inter_channel_phase_diff}",
    )


def test_streaming(r: TestRunner):
    eng = PhaseCoherenceEngine()
    sigs = generate_test_signals(duration=0.5)
    x = sigs["sine_440"]
    # fixed chunks
    m = eng.streaming_equivalence(x, chunk_sizes=[1024, 1024, 1024])
    r.check(
        "fixed-chunk streaming equivalence",
        m.streaming_equivalence_error is not None and m.streaming_equivalence_error < 1e-9,
        f"got {m.streaming_equivalence_error}",
    )
    # irregular
    m2 = eng.streaming_equivalence(x, chunk_sizes=[512, 2048, 300, 1500, 4096])
    r.check(
        "irregular-chunk streaming equivalence",
        m2.streaming_equivalence_error is not None and m2.streaming_equivalence_error < 1e-9,
        f"got {m2.streaming_equivalence_error}",
    )
    # reset behaviour
    sp = StreamingPhaseProcessor()
    sp.process_chunk(x[:1500])
    sp.reset()
    _, m3 = sp.process_chunk(x[:1500])
    r.check("reset clears boundary state", m3.boundary_phase_error is None)


def test_group_delay(r: TestRunner):
    eng = PhaseCoherenceEngine()
    sigs = generate_test_signals(duration=0.4)
    Z = stft_complex(sigs["chirp"], eng.cfg)
    phi = phase_from_complex(Z)
    gd = group_delay(phi, eng.analyzer.freqs, eng.n_fft)
    r.check("group delay finite", np.all(np.isfinite(gd)))
    r.check("group delay shape", gd.shape == phi.shape)


def test_codec_regression(r: TestRunner):
    """Existing HarmoniaCodec path must be unchanged when phase module is present but unused."""
    try:
        from harmonia import AcousticEncoder, SubBandDecoder, Config
    except ImportError as e:
        r.check("import harmonia", False, str(e))
        return
    cfg = Config()
    enc = AcousticEncoder(cfg, seed=7)
    dec = SubBandDecoder(cfg, seed=7)
    x = np.sin(2 * np.pi * 440 * np.arange(12000) / 24000).astype(np.float32)
    z = enc.encode(x)
    y = dec.decode(z, len(x))
    r.check("codec roundtrip length", len(y) == len(x))
    r.check("codec output finite", np.all(np.isfinite(y)))
    # phase engine analysis of the (random-weight) reconstruction
    eng = PhaseCoherenceEngine()
    m = eng.analyze(x.astype(np.float64), y.astype(np.float64))
    r.check("phase metrics finite on codec output",
            m.wrapped_phase_error_mean is not None and np.isfinite(m.wrapped_phase_error_mean))


def test_griffin_lim_optin(r: TestRunner):
    eng = PhaseCoherenceEngine(enable_reconstruction=False)
    sigs = generate_test_signals(duration=0.25)
    Z = stft_complex(sigs["sine_440"], eng.cfg)
    mag = np.abs(Z)
    try:
        eng.griffin_lim(mag, n_iter=4)
        r.check("griffin_lim blocked when disabled", False, "should have raised")
    except RuntimeError:
        r.check("griffin_lim blocked when disabled", True)

    eng2 = PhaseCoherenceEngine(enable_reconstruction=True)
    y = eng2.griffin_lim(mag, n_iter=8, n_samples=len(sigs["sine_440"]))
    r.check("griffin_lim runs when enabled", y is not None and np.all(np.isfinite(y)))
    r.check("griffin_lim length", len(y) == len(sigs["sine_440"]))


def test_metrics_export(r: TestRunner):
    eng = PhaseCoherenceEngine()
    sigs = generate_test_signals(duration=0.3)
    m = eng.analyze(sigs["sine_440"], sigs["sine_440"].copy())
    d = m.to_dict()
    r.check("metrics dict has keys", "wrapped_phase_error_mean" in d)
    r.check("metrics repr works", "PhaseMetrics" in repr(m))


def main():
    print("=" * 60)
    print("HarmoniaCodec Phase-Coherence Engine — test suite")
    print("=" * 60)
    runner = TestRunner()
    tests = [
        ("wrap_phase / circular", test_wrap_phase),
        ("pure sines", test_pure_sines),
        ("dual sine + chirp", test_dual_sine_and_chirp),
        ("impulse + transients", test_impulse_and_transients),
        ("stereo coherence", test_stereo),
        ("streaming", test_streaming),
        ("group delay", test_group_delay),
        ("codec regression", test_codec_regression),
        ("griffin-lim opt-in", test_griffin_lim_optin),
        ("metrics export", test_metrics_export),
    ]
    for name, fn in tests:
        print(f"\n[{name}]")
        runner.run(name, fn)

    print("\n" + "=" * 60)
    print(f"Results: {runner.passed} passed, {runner.failed} failed")
    if runner.errors:
        print("Failures:")
        for e in runner.errors:
            print(e)
    print("=" * 60)
    return 0 if runner.failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
