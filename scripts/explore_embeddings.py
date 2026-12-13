"""Exploration des embeddings pré-entraînés pour la recherche de samples (M4-E, #27).

Compare, sur une banque de one-shots de batterie étiquetés par leur nom de fichier :
    - mfcc  : référence simple (moyenne et écart-type de 20 MFCC, 40 dimensions) ;
    - panns : PANNs CNN14 pré-entraîné sur AudioSet (2048 dimensions, 32 kHz) ;
    - clap  : LAION-CLAP `laion/clap-htsat-unfused` (512 dimensions, 48 kHz).

Pour chaque modèle, le script mesure :
    - le temps de chargement et le temps d'encodage d'un sample (médiane, p95) ;
    - un test de bon sens : les plus proches voisins d'un kick sont-ils des kicks ?
      (précision du plus proche voisin, Precision@5, écart entre la similarité
      moyenne intra-classe et inter-classe).

Prérequis (hors pyproject.toml tant que le modèle n'est pas choisi) :
    python -m pip install panns-inference transformers
    PANNs : fichiers dans ~/panns_data (class_labels_indices.csv, Cnn14_mAP=0.431.pth)
    CLAP  : téléchargé automatiquement depuis Hugging Face au premier lancement

Exemples :
    python scripts/explore_embeddings.py data/samples/99drums
    python scripts/explore_embeddings.py data/samples/99drums --models mfcc panns --device cpu
"""

import argparse
import re
import time
from collections import Counter
from pathlib import Path

import librosa
import numpy as np

AUDIO_SUFFIXES = {".wav", ".aif", ".aiff", ".flac", ".mp3"}
PANNS_DIR = Path.home() / "panns_data"
PANNS_CHECKPOINT = PANNS_DIR / "Cnn14_mAP=0.431.pth"
CLAP_MODEL = "laion/clap-htsat-unfused"

# Classe déduite du nom du fichier (et de son dossier), dans cet ordre de priorité.
LABEL_PATTERNS = [
    ("open_hihat", r"open.?(hi.?hat|hat|hh)|\bohh?\b|ophat"),
    ("closed_hihat", r"hi.?hat|\bhats?\b|\bhh\b|\bchh?\b|closed"),
    ("kick", r"kick|\bkik\b|\bbd\b|bass.?drum"),
    ("snare", r"snare|\bsd\b|\bsnr\b"),
    ("clap", r"clap"),
    ("cymbal", r"crash|ride|cymbal|\bcym\b|splash|china"),
    ("tom", r"\btoms?\b|floor.?tom"),
    ("percussion", r"perc|shaker|cowbell|rim|conga|bongo|tamb|clave|wood|block|snap"),
]


def label_of(path: Path) -> str:
    """Devine la classe d'un sample à partir de son nom et de celui de son dossier."""
    text = f"{path.parent.name} {path.stem}".lower().replace("_", " ").replace("-", " ")
    for label, pattern in LABEL_PATTERNS:
        if re.search(pattern, text):
            return label
    return "other"


def find_samples(root: Path) -> list[Path]:
    """Tous les fichiers audio sous `root`, triés pour un ordre reproductible."""
    return sorted(p for p in root.rglob("*") if p.suffix.lower() in AUDIO_SUFFIXES)


def load_mono(path: Path, sample_rate: int, min_seconds: float) -> np.ndarray:
    """Charge un sample en mono à `sample_rate`, complété par du silence si trop court."""
    audio, _ = librosa.load(path, sr=sample_rate, mono=True)
    minimum = round(min_seconds * sample_rate)
    if audio.shape[0] < minimum:
        audio = np.pad(audio, (0, minimum - audio.shape[0]))
    return audio.astype(np.float32)


def resolve_device(device: str) -> str:
    """auto : puce graphique du Mac (mps) si disponible, sinon processeur."""
    if device != "auto":
        return device
    import torch

    return "mps" if torch.backends.mps.is_available() else "cpu"


class MfccEncoder:
    """Référence simple : moyenne et écart-type de 20 MFCC (40 dimensions)."""

    name = "mfcc"
    sample_rate = 44_100
    min_seconds = 0.1

    def encode(self, audio: np.ndarray) -> np.ndarray:
        mfcc = librosa.feature.mfcc(y=audio, sr=self.sample_rate, n_mfcc=20)
        return np.concatenate([mfcc.mean(axis=1), mfcc.std(axis=1)]).astype(np.float32)


class PannsEncoder:
    """PANNs CNN14 : sortie `embedding` (2048 dimensions) de la dernière couche cachée."""

    name = "panns"
    sample_rate = 32_000
    min_seconds = 1.0  # CNN14 réduit le temps par 32 : un son trop court ne passe pas.

    def __init__(self, device: str, model=None) -> None:
        import torch

        self.torch = torch
        self.device = device
        if model is None:
            from panns_inference.models import Cnn14

            model = Cnn14(
                sample_rate=32_000,
                window_size=1024,
                hop_size=320,
                mel_bins=64,
                fmin=50,
                fmax=14_000,
                classes_num=527,
            )
            if not PANNS_CHECKPOINT.is_file():
                raise SystemExit(f"Poids de PANNs absents : {PANNS_CHECKPOINT}")
            checkpoint = torch.load(PANNS_CHECKPOINT, map_location="cpu", weights_only=True)
            model.load_state_dict(checkpoint["model"])
        self.model = model.to(device).eval()

    def encode(self, audio: np.ndarray) -> np.ndarray:
        batch = self.torch.from_numpy(audio)[None, :].to(self.device)
        with self.torch.no_grad():
            output = self.model(batch, None)
        return output["embedding"][0].cpu().numpy().astype(np.float32)


class ClapEncoder:
    """LAION-CLAP : projection audio normalisée (512 dimensions)."""

    name = "clap"
    sample_rate = 48_000
    min_seconds = 0.1

    def __init__(self, device: str, padding: str, model=None, extractor=None) -> None:
        import torch
        from transformers import ClapFeatureExtractor, ClapModel

        self.torch = torch
        self.device = device
        self.padding = padding
        self.extractor = extractor or ClapFeatureExtractor.from_pretrained(CLAP_MODEL)
        self.model = (model or ClapModel.from_pretrained(CLAP_MODEL)).to(device).eval()

    def encode(self, audio: np.ndarray) -> np.ndarray:
        # Modèle « unfused » : une seule vue du spectrogramme (pas de fusion), et un
        # one-shot ne dépasse jamais 10 s, donc la troncature aléatoire ne s'applique pas.
        inputs = self.extractor(
            audio,
            sampling_rate=self.sample_rate,
            padding=self.padding,
            truncation="rand_trunc",
            return_tensors="pt",
        )
        inputs = {key: value.to(self.device) for key, value in inputs.items()}
        with self.torch.no_grad():
            output = self.model.get_audio_features(**inputs)
        # Selon la version de transformers : un tenseur, ou une sortie avec `pooler_output`.
        features = output if isinstance(output, self.torch.Tensor) else output.pooler_output
        return features[0].cpu().numpy().astype(np.float32)


def neighbour_scores(vectors: np.ndarray, labels: list[str]) -> dict[str, float]:
    """Test de bon sens sur les vecteurs : les voisins d'un sample sont-ils de sa classe ?"""
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    unit = np.divide(vectors, norms, out=np.zeros_like(vectors), where=norms > 0)
    similarity = unit @ unit.T
    np.fill_diagonal(similarity, -np.inf)  # un sample n'est pas son propre voisin
    names = np.asarray(labels)
    same = names[:, None] == names[None, :]
    np.fill_diagonal(same, False)

    order = np.argsort(-similarity, axis=1)
    nearest = same[np.arange(len(names)), order[:, 0]]
    top5 = np.take_along_axis(same, order[:, :5], axis=1).mean(axis=1)

    finite = np.isfinite(similarity)
    intra = similarity[same & finite].mean()
    inter = similarity[~same & finite].mean()
    return {
        "1-NN": float(nearest.mean()),
        "P@5": float(top5.mean()),
        "intra": float(intra),
        "inter": float(inter),
    }


def build_encoder(name: str, device: str, clap_padding: str):
    if name == "mfcc":
        return MfccEncoder()
    if name == "panns":
        return PannsEncoder(device)
    if name == "clap":
        return ClapEncoder(device, clap_padding)
    raise SystemExit(f"Modèle inconnu : {name}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare des embeddings sur des one-shots.")
    parser.add_argument("root", type=Path, help="Dossier des samples (sous-dossiers compris).")
    parser.add_argument(
        "--models", nargs="+", default=["mfcc", "panns", "clap"], help="mfcc, panns, clap."
    )
    parser.add_argument("--device", default="auto", help="auto, cpu ou mps.")
    parser.add_argument(
        "--clap-padding",
        default="repeatpad",
        choices=["repeatpad", "repeat", "pad"],
        help="Complément des sons courts jusqu'à 10 s pour CLAP (repeatpad = répétition).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("workspace/embeddings"),
        help="Dossier des vecteurs calculés (ignoré par Git).",
    )
    args = parser.parse_args()

    paths = find_samples(args.root)
    if not paths:
        raise SystemExit(f"Aucun fichier audio dans {args.root}")
    labels = [label_of(path) for path in paths]
    counts = Counter(labels)
    print(f"{len(paths)} samples : " + ", ".join(f"{k} {v}" for k, v in counts.most_common()))
    kept = [i for i, label in enumerate(labels) if label != "other" and counts[label] >= 2]
    print(f"Test de bon sens sur {len(kept)} samples (classes connues, au moins 2 exemples)\n")

    device = resolve_device(args.device)
    args.output.mkdir(parents=True, exist_ok=True)
    results = []
    for name in args.models:
        print(f"== {name}")
        start = time.perf_counter()
        encoder = build_encoder(name, device, args.clap_padding)
        load_time = time.perf_counter() - start

        vectors, durations = [], []
        for path in paths:
            audio = load_mono(path, encoder.sample_rate, encoder.min_seconds)
            start = time.perf_counter()
            vectors.append(encoder.encode(audio))
            durations.append(time.perf_counter() - start)
        matrix = np.stack(vectors)
        timing = np.asarray(durations[1:] or durations) * 1000.0  # sans le 1er (préchauffage)
        scores = neighbour_scores(matrix[kept], [labels[i] for i in kept])

        np.savez(
            args.output / f"{name}.npz",
            vectors=matrix,
            labels=np.asarray(labels),
            paths=np.asarray([str(p) for p in paths]),
        )
        print(
            f"  dimension {matrix.shape[1]}, chargement {load_time:.1f} s, encodage "
            f"médiane {np.median(timing):.1f} ms, p95 {np.percentile(timing, 95):.1f} ms"
        )
        print(
            f"  1-NN {scores['1-NN']:.3f} | P@5 {scores['P@5']:.3f} | similarité intra "
            f"{scores['intra']:.3f} / inter {scores['inter']:.3f}\n"
        )
        results.append((name, matrix.shape[1], np.median(timing), scores))

    print(f"Bilan (matériel : {device}) :")
    print(f"  {'modèle':<7} {'dim':>5} {'ms/sample':>10} {'1-NN':>6} {'P@5':>6} {'écart':>6}")
    for name, dim, median_ms, scores in results:
        gap = scores["intra"] - scores["inter"]
        print(
            f"  {name:<7} {dim:>5} {median_ms:>10.1f} {scores['1-NN']:>6.3f} "
            f"{scores['P@5']:>6.3f} {gap:>6.3f}"
        )


if __name__ == "__main__":
    main()
