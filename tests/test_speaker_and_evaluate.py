"""Tests for speaker_attribution.py (features, F0, CMVN, Lance-Williams, ONNX) and evaluate.py (Hungarian, DER)."""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np

import evaluate
import speaker_attribution as sa


def _naive_agglomerative(features: np.ndarray, k: int) -> np.ndarray:
    """Reference O(N^3) average-linkage cosine agglomerative clustering."""
    count = features.shape[0]
    similarity = sa.cosine_similarity(features)
    clusters: list[list[int]] = [[i] for i in range(count)]
    while len(clusters) > k:
        best_pair = (0, 1)
        best_score = -np.inf
        for a in range(len(clusters)):
            for b in range(a + 1, len(clusters)):
                score = float(similarity[np.ix_(clusters[a], clusters[b])].mean())
                if score > best_score:
                    best_score = score
                    best_pair = (a, b)
        a, b = best_pair
        clusters[a] = clusters[a] + clusters[b]
        del clusters[b]
    labels = np.empty(count, dtype=int)
    for idx, members in enumerate(clusters):
        labels[members] = idx
    return labels


def _canonical_partition(labels: np.ndarray) -> list[tuple[int, ...]]:
    groups: dict[int, list[int]] = {}
    for i, lbl in enumerate(labels):
        groups.setdefault(int(lbl), []).append(i)
    return sorted(tuple(v) for v in groups.values())


def test_lance_williams_matches_naive_agglomerative() -> None:
    rng = np.random.default_rng(42)
    centers = rng.normal(size=(4, 16))
    pts = np.vstack([centers[i % 4] + 0.35 * rng.normal(size=16) for i in range(28)])

    for k in (2, 3, 4, 6):
        fast = sa.agglomerative(pts, k)
        ref = _naive_agglomerative(pts, k)
        assert _canonical_partition(fast) == _canonical_partition(ref)


def test_lance_williams_speed_on_large_n() -> None:
    rng = np.random.default_rng(123)
    pts = rng.normal(size=(1000, 53))
    started = time.perf_counter()
    labels = sa.agglomerative(pts, 4)
    elapsed = time.perf_counter() - started
    assert labels.shape == (1000,)
    assert len(np.unique(labels)) == 4
    assert elapsed < 0.3, f"Lance-Williams clustering on N=1000 took too long: {elapsed:.3f}s"


def test_mfcc_delta_cmvn_and_f0_imputation() -> None:
    sr = sa.SAMPLE_RATE
    t = np.arange(int(3.0 * sr)) / sr
    # Synthesize 2 voiced units with distinct F0/timbre + 1 unvoiced white-noise unit
    spk_a = 0.5 * np.sin(2 * np.pi * 130 * t[:sr]) + 0.25 * np.sin(2 * np.pi * 260 * t[:sr])
    spk_b = 0.5 * np.sin(2 * np.pi * 240 * t[:sr]) + 0.25 * np.sin(2 * np.pi * 720 * t[:sr])
    rng = np.random.default_rng(7)
    unvoiced = 0.05 * rng.normal(size=sr)
    waveform = np.concatenate([spk_a, spk_b, unvoiced]).astype(np.float32)

    units = [(0.05, 0.95), (1.05, 1.95), (2.05, 2.95)]
    vecs, kept = sa.extract_mfcc_features(waveform, units)
    assert len(vecs) == 3
    assert len(kept) == 3
    # 12 static + 12 delta -> mean + std = 48 acoustic + 5 prosody = 53 dims
    assert vecs[0].shape == (53,)

    # Check F0 accuracy on voiced units
    f0_a = sa.estimate_f0(spk_a.astype(np.float32))
    voiced_a = f0_a[f0_a > 0]
    assert voiced_a.size > 0
    assert abs(float(np.median(voiced_a)) - 130.0) < 2.0

    f0_b = sa.estimate_f0(spk_b.astype(np.float32))
    voiced_b = f0_b[f0_b > 0]
    assert voiced_b.size > 0
    assert abs(float(np.median(voiced_b)) - 240.0) < 2.0

    # Check unvoiced F0 imputation uses median of voiced units instead of 0.0
    mat = np.vstack(vecs)
    mat[2, -5] = 0.0
    mat[2, -3] = 0.0
    imputed = sa.impute_unvoiced_f0(mat)
    expected_median = float(np.median(mat[:2, -5]))
    assert np.isclose(imputed[2, -5], expected_median)

    # Check default prosody weight is balanced (0.5, not 6.0)
    assert sa.DEFAULT_PROSODY_WEIGHT == 0.5
    weights = sa.feature_weights(sa.DEFAULT_PROSODY_WEIGHT)
    assert weights.shape == (53,)
    assert np.all(weights[:48] == 1.0)
    assert np.all(weights[48:] == 0.5)


def test_log_fbank_and_onnx_encoder_interface(tmp_path: Path, monkeypatch) -> None:
    sr = sa.SAMPLE_RATE
    t = np.arange(sr) / sr
    seg = (0.3 * np.sin(2 * np.pi * 200 * t)).astype(np.float32)
    fbank = sa.compute_log_fbank(seg)
    assert fbank.ndim == 2
    assert fbank.shape[1] == 80
    assert np.isfinite(fbank).all()
    assert abs(float(fbank.mean())) < 1e-4

    # Mock onnxruntime InferenceSession to verify OnnxSpeakerEncoder L2 normalization
    fake_model = tmp_path / "dummy.onnx"
    fake_model.write_bytes(b"mock")

    class FakeInput:
        name = "feats"
        shape = [1, "T", 80]

    class FakeSession:
        def __init__(self, *args, **kwargs) -> None:
            pass

        def get_inputs(self):
            return [FakeInput()]

        def run(self, outputs, feed):
            x = feed["feats"]
            assert x.ndim == 3 and x.shape[2] == 80
            return [np.array([[3.0, 4.0, 0.0]], dtype=np.float32)]

    import onnxruntime as ort
    monkeypatch.setattr(ort, "InferenceSession", FakeSession)
    enc = sa.OnnxSpeakerEncoder(fake_model)
    emb = enc.encode(seg)
    assert emb.shape == (3,)
    assert np.isclose(np.linalg.norm(emb), 1.0)
    assert np.allclose(emb, [0.6, 0.8, 0.0])


def test_hungarian_more_than_5_speakers_and_unbalanced_ref_gt_hyp() -> None:
    # 7 speakers permutation (previously raised ValueError for >5)
    n = 7
    ref = [{"start": i * 2.0, "end": (i + 1) * 2.0, "speaker": f"R{i}"} for i in range(n)]
    perm = [3, 6, 0, 5, 1, 4, 2]
    hyp = [{"start": i * 2.0, "end": (i + 1) * 2.0, "speaker": f"H{perm[i]}"} for i in range(n)]
    mapping, _ = evaluate.speaker_mapping(ref, hyp)
    assert len(mapping) == n
    for i in range(n):
        assert mapping[f"R{i}"] == f"H{perm[i]}"

    # len(ref) > len(hyp): R0 is longest (10s) but completely missed; R1 (3s) & R2 (2s) overlap H0 & H1
    ref_unbal = [
        {"start": 0.0, "end": 10.0, "speaker": "R0"},
        {"start": 10.0, "end": 13.0, "speaker": "R1"},
        {"start": 13.0, "end": 15.0, "speaker": "R2"},
    ]
    hyp_unbal = [
        {"start": 10.0, "end": 13.0, "speaker": "H0"},
        {"start": 13.0, "end": 15.0, "speaker": "H1"},
    ]
    mapping_unbal, _ = evaluate.speaker_mapping(ref_unbal, hyp_unbal)
    assert mapping_unbal == {"R1": "H0", "R2": "H1"}


def test_der_and_full_confusion_matrix() -> None:
    # Reference: A [0, 4] (4s), B [4, 8] (4s) -> scored_speech = 8s
    # Hypothesis: H0 [0, 3] (3s matches A, 1s miss on A), H0 [4, 6] (2s confusion on B),
    #             H1 [6, 8] (2s matches B), H1 [8, 10] (2s false alarm)
    ref = [
        {"start": 0.0, "end": 4.0, "speaker": "A"},
        {"start": 4.0, "end": 8.0, "speaker": "B"},
    ]
    hyp = [
        {"start": 0.0, "end": 3.0, "speaker": "H0"},
        {"start": 4.0, "end": 6.0, "speaker": "H0"},
        {"start": 6.0, "end": 8.0, "speaker": "H1"},
        {"start": 8.0, "end": 10.0, "speaker": "H1"},
    ]
    res = evaluate.evaluate_speakers(ref, hyp)
    assert res["available"] is True
    assert res["mapping"] == {"A": "H0", "B": "H1"}
    assert res["scored_speech_s"] == 8.0
    assert res["miss_s"] == 1.0
    assert res["false_alarm_s"] == 2.0
    assert res["confusion_s"] == 2.0
    assert res["der"] == round((1.0 + 2.0 + 2.0) / 8.0, 4)
    # Confusion matrix must include partial unattributed seconds on A AND both H0 & H1 on B
    assert res["confusion_seconds"]["A"]["H0"] == 3.0
    assert res["confusion_seconds"]["A"]["<未归属>"] == 1.0
    assert res["confusion_seconds"]["B"]["H0"] == 2.0
    assert res["confusion_seconds"]["B"]["H1"] == 2.0


def test_speaker_attribution_silero_vad_and_auto_fallback(monkeypatch) -> None:
    sr = sa.SAMPLE_RATE
    # Real WAV test if present
    wav = Path(__file__).resolve().parent.parent / "data" / "raw" / "meeting_01.wav"
    if wav.is_file():
        waveform = sa.load_audio(wav)
        regions, mode = sa.detect_speech_regions(waveform, vad_mode="silero", min_region_ms=300, merge_gap_ms=200)
        assert mode == "silero"
        assert len(regions) >= 1
        assert all(end > start >= 0.0 for start, end in regions)

    # Auto mode must fall back cleanly to energy+ZCR if Silero fails
    t = np.arange(int(2.0 * sr)) / sr
    synthetic = np.concatenate([
        np.zeros(int(0.5 * sr), dtype=np.float32),
        (0.4 * np.sin(2 * np.pi * 220 * t[:sr])).astype(np.float32),
        np.zeros(int(0.5 * sr), dtype=np.float32),
    ])

    def fail_silero(*args, **kwargs):
        raise RuntimeError("mock silero failure")

    monkeypatch.setattr(sa, "detect_regions_silero", fail_silero)
    regions_fb, mode_fb = sa.detect_speech_regions(synthetic, vad_mode="auto", min_region_ms=300)
    assert mode_fb == "energy"
    assert len(regions_fb) >= 1
