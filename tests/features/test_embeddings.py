import numpy as np
import pytest

from soundfinder.features.embeddings import (
    FEATURE_VERSION,
    EmbeddingError,
    resolve_device,
    to_mono,
)
from soundfinder.indexing.contracts import AudioData


def test_to_mono_averages_channels():
    stereo = np.array([[1.0, 0.0], [0.0, 1.0]])
    np.testing.assert_allclose(to_mono(stereo), [0.5, 0.5])


def test_to_mono_rejects_three_dimensions():
    with pytest.raises(EmbeddingError):
        to_mono(np.zeros((1, 2, 3)))


class _FakeTorch:
    """Faux module torch : seule la disponibilité du matériel compte ici."""

    def __init__(self, cuda: bool, mps: bool) -> None:
        self.cuda = type("Cuda", (), {"is_available": staticmethod(lambda: cuda)})()
        mps_module = type("Mps", (), {"is_available": staticmethod(lambda: mps)})()
        self.backends = type("Backends", (), {"mps": mps_module})()


@pytest.mark.parametrize(
    ("cuda", "mps", "expected"),
    [(True, True, "cuda"), (False, True, "mps"), (False, False, "cpu")],
)
def test_resolve_device_prefers_cuda_then_mps(cuda, mps, expected):
    assert resolve_device(_FakeTorch(cuda, mps), "auto") == expected
    assert resolve_device(_FakeTorch(cuda, mps), "cpu") == "cpu"


# Les tests suivants demandent PyTorch et transformers (dépendance optionnelle).
# Ils utilisent un petit modèle CLAP non entraîné : rien n'est téléchargé, on vérifie
# les formats et les validations, pas la qualité des embeddings.


@pytest.fixture(scope="module")
def encoder():
    pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    from soundfinder.features.embeddings import ClapEncoder

    config = transformers.ClapConfig(
        text_config=transformers.ClapTextConfig(
            vocab_size=100,
            hidden_size=32,
            num_hidden_layers=1,
            num_attention_heads=4,
            intermediate_size=37,
        ).to_dict(),
        audio_config=transformers.ClapAudioConfig(depths=[1, 1, 1, 1]).to_dict(),
    )
    return ClapEncoder(
        device="cpu",
        model=transformers.ClapModel(config),
        feature_extractor=transformers.ClapFeatureExtractor(),
    )


def _click(sample_rate: int = 48_000, seconds: float = 0.3) -> np.ndarray:
    t = np.arange(round(sample_rate * seconds)) / sample_rate
    return (np.sin(2 * np.pi * 60 * t) * np.exp(-t * 15)).astype(np.float32)


def test_embedding_is_a_unit_vector_of_512_values(encoder):
    vector = encoder.encode_array(_click(), 48_000)
    assert vector.shape == (512,)
    assert vector.dtype == np.float32
    assert np.linalg.norm(vector) == pytest.approx(1.0, abs=1e-5)


def test_embedding_is_reproducible(encoder):
    np.testing.assert_array_equal(
        encoder.encode_array(_click(), 48_000), encoder.encode_array(_click(), 48_000)
    )


def test_stereo_is_encoded_as_its_mono_average(encoder):
    mono = _click()
    stereo = np.stack([mono, mono])
    np.testing.assert_allclose(
        encoder.encode_array(stereo, 48_000), encoder.encode_array(mono, 48_000), atol=1e-6
    )


def test_other_sample_rates_are_resampled(encoder):
    assert encoder.encode_array(_click(44_100), 44_100).shape == (512,)


def test_encoder_is_a_feature_encoder_for_the_indexer(encoder):
    audio = AudioData(samples=_click(44_100), sample_rate=44_100)
    assert encoder(audio).shape == (512,)
    assert encoder.feature_version == FEATURE_VERSION == "embed_v1"


@pytest.mark.parametrize(
    ("samples", "sample_rate"),
    [
        (np.zeros(0, dtype=np.float32), 48_000),
        (np.array([0.1, np.nan, 0.2], dtype=np.float32), 48_000),
        (np.ones(100, dtype=np.float32), 0),
    ],
    ids=["empty", "nan", "invalid_rate"],
)
def test_invalid_signals_are_rejected(encoder, samples, sample_rate):
    with pytest.raises(EmbeddingError):
        encoder.encode_array(samples, sample_rate)


def test_unknown_padding_is_rejected():
    from soundfinder.features.embeddings import ClapEncoder

    with pytest.raises(EmbeddingError):
        ClapEncoder(padding="zeros")
