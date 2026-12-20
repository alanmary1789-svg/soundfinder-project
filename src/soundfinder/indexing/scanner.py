from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

from soundfinder.indexing.contracts import AudioDecoder, FeatureEncoder, InstrumentClassifier
from soundfinder.storage import SampleDatabase, SampleRecord

SUPPORTED_EXTENSIONS: frozenset[str] = frozenset({".wav", ".mp3"})
ProgressCallback = Callable[[int, int, Path], None]


@dataclass(slots=True)
class IndexingReport:
    """Bilan d'une exécution d'indexation de bibliothèque locale."""

    scanned: int = 0
    indexed: int = 0
    skipped: int = 0
    errors: int = 0
    deleted: int = 0
    elapsed_seconds: float = 0.0
    discovery_seconds: float = 0.0
    decode_seconds: float = 0.0
    encode_seconds: float = 0.0
    classification_seconds: float = 0.0
    storage_seconds: float = 0.0
    cleanup_seconds: float = 0.0


class LibraryIndexer:
    """Orchestre le scan incrémental d'un dossier de samples vers SQLite."""

    def __init__(
        self,
        db: SampleDatabase,
        decoder: AudioDecoder,
        encoder: FeatureEncoder,
        classifier: InstrumentClassifier | None = None,
    ) -> None:
        self.db = db
        self.decoder = decoder
        self.encoder = encoder
        self.classifier = classifier

    @staticmethod
    def discover_audio_files(root_dir: Path) -> list[Path]:
        """Liste récursivement les fichiers WAV et MP3 triés par chemin."""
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
        """Indexe un répertoire local sans modifier les fichiers originaux."""
        started_at = perf_counter()
        root = Path(root_dir).expanduser().resolve()
        discovery_started_at = perf_counter()
        audio_files = self.discover_audio_files(root)
        discovery_elapsed = perf_counter() - discovery_started_at
        total = len(audio_files)

        report = IndexingReport(
            scanned=total,
            discovery_seconds=discovery_elapsed,
        )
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
            cleanup_started_at = perf_counter()
            report.deleted = self.db.delete_missing_paths(active_paths, root=root)
            report.cleanup_seconds = perf_counter() - cleanup_started_at

        report.elapsed_seconds = perf_counter() - started_at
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
            storage_started_at = perf_counter()
            try:
                self.db.upsert_sample(
                    SampleRecord(
                        file_path=str(file_path),
                        file_size=0,
                        mtime_ns=0,
                        format=ext,
                        status="error",
                        error_message=f"Erreur système : {exc}",
                    )
                )
            finally:
                report.storage_seconds += perf_counter() - storage_started_at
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
            decode_started_at = perf_counter()
            try:
                audio = self.decoder(file_path)
            finally:
                report.decode_seconds += perf_counter() - decode_started_at

            encode_started_at = perf_counter()
            try:
                vector = self.encoder(audio)
            finally:
                report.encode_seconds += perf_counter() - encode_started_at

            channels = 1 if audio.samples.ndim == 1 else int(audio.samples.shape[0])
            duration_sec = float(audio.duration)

            instrument_class = existing.instrument_class if existing else None
            class_confidence = existing.class_confidence if existing else None
            classifier_version = existing.classifier_version if existing else None

            if self.classifier is not None:
                classification_started_at = perf_counter()
                try:
                    prediction = self.classifier(audio, vector)
                    instrument_class = prediction.instrument_class
                    class_confidence = prediction.confidence
                    classifier_version = prediction.classifier_version
                finally:
                    report.classification_seconds += (
                        perf_counter() - classification_started_at
                    )

            storage_started_at = perf_counter()
            try:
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
            finally:
                report.storage_seconds += perf_counter() - storage_started_at
            report.indexed += 1
        except Exception as exc:  # noqa: BLE001
            storage_started_at = perf_counter()
            try:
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
            finally:
                report.storage_seconds += perf_counter() - storage_started_at
            report.errors += 1


def create_library_indexer(
    db: SampleDatabase,
    decoder: AudioDecoder,
    encoder: FeatureEncoder,
    classifier: InstrumentClassifier | None = None,
) -> LibraryIndexer:
    """Construit un indexeur avec ses dépendances audio explicites."""
    return LibraryIndexer(
        db=db,
        decoder=decoder,
        encoder=encoder,
        classifier=classifier,
    )
