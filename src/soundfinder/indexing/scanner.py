from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from soundfinder.indexing.contracts import (
    AudioDecoder,
    FeatureEncoder,
    InstrumentClassifier,
    stub_encode,
    stub_load_audio,
)
from soundfinder.storage import SampleDatabase, SampleRecord

SUPPORTED_EXTENSIONS: frozenset[str] = frozenset({".wav", ".mp3"})
ProgressCallback = Callable[[int, int, Path], None]


@dataclass(slots=True)
class IndexingReport:
    """Bilan d'une exÃ©cution d'indexation de bibliothÃ¨que locale."""

    scanned: int = 0
    indexed: int = 0
    skipped: int = 0
    errors: int = 0
    deleted: int = 0


class LibraryIndexer:
    """Orchestre le scan incrÃ©mental d'un dossier de samples vers SQLite."""

    def __init__(
        self,
        db: SampleDatabase,
        decoder: AudioDecoder = stub_load_audio,
        encoder: FeatureEncoder = stub_encode,
        classifier: InstrumentClassifier | None = None,
    ) -> None:
        self.db = db
        self.decoder = decoder
        self.encoder = encoder
        self.classifier = classifier

    @staticmethod
    def discover_audio_files(root_dir: Path) -> list[Path]:
        """Liste rÃ©cursivement les fichiers WAV et MP3 triÃ©s par chemin."""
        if not root_dir.exists():
            raise FileNotFoundError(f"Dossier introuvable : {root_dir}")
        if not root_dir.is_dir():
            raise NotADirectoryError(f"Le chemin n'est pas un dossier : {root_dir}")

        files = [
            path
            for path in root_dir.rglob("*")
            if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS
        ]
        return sorted(files)

    def index_directory(
        self,
        root_dir: str | Path,
        feature_version: str = "dsp_v1",
        force_reindex: bool = False,
        cleanup_missing: bool = True,
        progress_callback: ProgressCallback | None = None,
    ) -> IndexingReport:
        """Indexe un rÃ©pertoire local sans modifier les fichiers originaux."""
        root = Path(root_dir).expanduser().resolve()
        audio_files = self.discover_audio_files(root)
        total = len(audio_files)

        report = IndexingReport(scanned=total)
        active_paths: list[Path] = []

        for idx, file_path in enumerate(audio_files, start=1):
            if progress_callback is not None:
                progress_callback(idx, total, file_path)

            active_paths.append(file_path)
            self._process_single_file(
                file_path=file_path,
                feature_version=feature_version,
                force_reindex=force_reindex,
                report=report,
            )

        if cleanup_missing:
            report.deleted = self.db.delete_missing_paths(active_paths)

        return report

    def _process_single_file(
        self,
        file_path: Path,
        feature_version: str,
        force_reindex: bool,
        report: IndexingReport,
    ) -> None:
        ext = file_path.suffix.lstrip(".").lower()
        try:
            stat = file_path.stat()
            file_size = int(stat.st_size)
            mtime_ns = int(stat.st_mtime_ns)
        except OSError as exc:
            self.db.upsert_sample(
                SampleRecord(
                    file_path=str(file_path),
                    file_size=0,
                    mtime_ns=0,
                    format=ext,
                    status="error",
                    error_message=f"Erreur systÃ¨me : {exc}",
                )
            )
            report.errors += 1
            return

        existing = self.db.get_sample_by_path(file_path)
        if (
            not force_reindex
            and existing is not None
            and existing.status == "indexed"
            and existing.file_size == file_size
            and existing.mtime_ns == mtime_ns
        ):
            report.skipped += 1
            return

        try:
            audio = self.decoder(file_path)
            vector = self.encoder(audio)

            channels = 1 if audio.samples.ndim == 1 else int(audio.samples.shape[0])
            duration_sec = float(audio.duration)

            instrument_class = existing.instrument_class if existing else None
            class_confidence = existing.class_confidence if existing else None
            classifier_version = existing.classifier_version if existing else None

            if self.classifier is not None:
                prediction = self.classifier(audio, vector)
                instrument_class = prediction.instrument_class
                class_confidence = prediction.confidence
                classifier_version = prediction.classifier_version

            sample_id = self.db.upsert_sample(
                SampleRecord(
                    file_path=str(file_path),
                    file_size=file_size,
                    mtime_ns=mtime_ns,
                    format=ext,
                    sample_rate=int(audio.sample_rate),
                    channels=channels,
                    duration_sec=duration_sec,
                    instrument_class=instrument_class,
                    class_confidence=class_confidence,
                    classifier_version=classifier_version,
                    status="indexed",
                    error_message=None,
                )
            )
            self.db.upsert_vector(
                sample_id=sample_id,
                vector=vector,
                feature_version=feature_version,
            )
            report.indexed += 1
        except Exception as exc:  # noqa: BLE001
            self.db.upsert_sample(
                SampleRecord(
                    file_path=str(file_path),
                    file_size=file_size,
                    mtime_ns=mtime_ns,
                    format=ext,
                    status="error",
                    error_message=str(exc),
                )
            )
            report.errors += 1
