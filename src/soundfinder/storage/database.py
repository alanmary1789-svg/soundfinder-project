from __future__ import annotations

import sqlite3
from collections.abc import Iterable, Sequence
from pathlib import Path
from types import TracebackType
from typing import Self

import numpy as np
from numpy.typing import NDArray

from soundfinder.storage.models import SampleRecord

_SCHEMA_PATH = Path(__file__).with_name("schema.sql")
_NO_END_SENTINEL = -1.0


def _normalize_path(file_path: str | Path) -> str:
    """Retourne un chemin canonique cohérent sous Windows, macOS et Linux."""
    return str(Path(file_path).expanduser().resolve())


def _encode_end_sec(end_sec: float | None) -> float:
    return _NO_END_SENTINEL if end_sec is None else float(end_sec)


def _decode_end_sec(raw_end_sec: float) -> float | None:
    return None if raw_end_sec < 0.0 else float(raw_end_sec)


class SampleDatabase:
    """Interface de persistance SQLite pour la banque de samples locale."""

    def __init__(self, db_path: str | Path, timeout: float = 30.0) -> None:
        self.db_path = str(db_path)
        self.conn = sqlite3.connect(self.db_path, timeout=timeout)
        self.conn.row_factory = sqlite3.Row
        self._initialize()

    def _initialize(self) -> None:
        schema_sql = _SCHEMA_PATH.read_text(encoding="utf-8")
        with self.conn:
            self.conn.executescript(schema_sql)

    def close(self) -> None:
        self.conn.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        self.close()

    @staticmethod
    def _row_to_record(row: sqlite3.Row) -> SampleRecord:
        return SampleRecord(
            id=int(row["id"]),
            file_path=str(row["file_path"]),
            start_sec=float(row["start_sec"]),
            end_sec=_decode_end_sec(float(row["end_sec"])),
            file_size=int(row["file_size"]),
            mtime_ns=int(row["mtime_ns"]),
            format=str(row["format"]),
            sample_rate=row["sample_rate"],
            channels=row["channels"],
            duration_sec=row["duration_sec"],
            instrument_class=row["instrument_class"],
            class_confidence=row["class_confidence"],
            classifier_version=row["classifier_version"],
            status=str(row["status"]),
            error_message=row["error_message"],
            updated_at=row["updated_at"],
        )

    def upsert_sample(self, record: SampleRecord) -> int:
        """Insère ou met à jour un sample et retourne son identifiant."""
        norm_path = _normalize_path(record.file_path)
        db_end_sec = _encode_end_sec(record.end_sec)

        query = """
            INSERT INTO samples (
                file_path, start_sec, end_sec, file_size, mtime_ns, format,
                sample_rate, channels, duration_sec,
                instrument_class, class_confidence, classifier_version,
                status, error_message, updated_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, datetime('now'))
            ON CONFLICT(file_path, start_sec, end_sec) DO UPDATE SET
                file_size = excluded.file_size,
                mtime_ns = excluded.mtime_ns,
                format = excluded.format,
                sample_rate = excluded.sample_rate,
                channels = excluded.channels,
                duration_sec = excluded.duration_sec,
                instrument_class = excluded.instrument_class,
                class_confidence = excluded.class_confidence,
                classifier_version = excluded.classifier_version,
                status = excluded.status,
                error_message = excluded.error_message,
                updated_at = datetime('now')
            RETURNING id;
        """
        params = (
            norm_path,
            float(record.start_sec),
            db_end_sec,
            record.file_size,
            record.mtime_ns,
            record.format,
            record.sample_rate,
            record.channels,
            record.duration_sec,
            record.instrument_class,
            record.class_confidence,
            record.classifier_version,
            record.status,
            record.error_message,
        )
        with self.conn:
            cursor = self.conn.execute(query, params)
            row = cursor.fetchone()
        if row is None:
            raise RuntimeError(f"Échec de l'insertion pour {norm_path}")
        return int(row["id"])

    def get_sample_by_path(
        self,
        file_path: str | Path,
        start_sec: float = 0.0,
        end_sec: float | None = None,
    ) -> SampleRecord | None:
        """Récupère un sample par chemin et bornes temporelles."""
        norm_path = _normalize_path(file_path)
        db_end_sec = _encode_end_sec(end_sec)
        cursor = self.conn.execute(
            """
            SELECT * FROM samples
            WHERE file_path = ? AND start_sec = ? AND end_sec = ?;
            """,
            (norm_path, float(start_sec), db_end_sec),
        )
        row = cursor.fetchone()
        return None if row is None else self._row_to_record(row)

    def get_samples_by_ids(self, sample_ids: Sequence[int]) -> list[SampleRecord]:
        """Récupère les métadonnées des Top-K samples dans l'ordre exact demandé."""
        if not sample_ids:
            return []

        unique_ids = list(dict.fromkeys(sample_ids))
        placeholders = ",".join("?" for _ in unique_ids)
        rows = self.conn.execute(
            f"SELECT * FROM samples WHERE id IN ({placeholders});",
            unique_ids,
        ).fetchall()

        by_id = {int(row["id"]): self._row_to_record(row) for row in rows}
        return [by_id[sid] for sid in sample_ids if sid in by_id]

    def update_classification(
        self,
        sample_id: int,
        instrument_class: str,
        class_confidence: float,
        classifier_version: str,
    ) -> None:
        """Met à jour la prédiction ML sans redécoder ni réindexer l'audio."""
        query = """
            UPDATE samples
            SET instrument_class = ?,
                class_confidence = ?,
                classifier_version = ?,
                updated_at = datetime('now')
            WHERE id = ?;
        """
        with self.conn:
            self.conn.execute(
                query,
                (instrument_class, class_confidence, classifier_version, sample_id),
            )

    def upsert_vector(
        self,
        sample_id: int,
        vector: NDArray[np.float32],
        feature_version: str,
    ) -> None:
        """Valide et sérialise un vecteur 1D float32 en BLOB SQLite."""
        arr = np.asarray(vector, dtype=np.float32).ravel()
        if arr.size == 0 or not np.all(np.isfinite(arr)):
            raise ValueError(
                f"Vecteur invalide (vide ou NaN/Inf) pour sample_id={sample_id}"
            )

        query = """
            INSERT INTO sample_vectors (sample_id, feature_version, dim, vector_blob)
            VALUES (?, ?, ?, ?)
            ON CONFLICT(sample_id, feature_version) DO UPDATE SET
                dim = excluded.dim,
                vector_blob = excluded.vector_blob;
        """
        with self.conn:
            self.conn.execute(
                query,
                (sample_id, feature_version, int(arr.shape[0]), arr.tobytes()),
            )

    def fetch_vectors(
        self,
        feature_version: str,
        instrument_class: str | None = None,
    ) -> tuple[list[int], NDArray[np.float32]]:
        """Charge les identifiants et la matrice (N, dim) des vecteurs valides."""
        if instrument_class is not None:
            query = """
                SELECT v.sample_id, v.dim, v.vector_blob
                FROM sample_vectors v
                JOIN samples s ON s.id = v.sample_id
                WHERE s.status = 'indexed'
                  AND v.feature_version = ?
                  AND s.instrument_class = ?
                ORDER BY v.sample_id ASC;
            """
            rows = self.conn.execute(
                query, (feature_version, instrument_class)
            ).fetchall()
        else:
            query = """
                SELECT v.sample_id, v.dim, v.vector_blob
                FROM sample_vectors v
                JOIN samples s ON s.id = v.sample_id
                WHERE s.status = 'indexed'
                  AND v.feature_version = ?
                ORDER BY v.sample_id ASC;
            """
            rows = self.conn.execute(query, (feature_version,)).fetchall()

        if not rows:
            return [], np.empty((0, 0), dtype=np.float32)

        expected_dim = int(rows[0]["dim"])
        sample_ids: list[int] = []
        vectors: list[NDArray[np.float32]] = []

        for row in rows:
            dim = int(row["dim"])
            if dim != expected_dim:
                raise ValueError(
                    f"Dimension incohérente pour sample_id={row['sample_id']}: "
                    f"{dim} != {expected_dim}"
                )
            vec = np.frombuffer(row["vector_blob"], dtype=np.float32).copy()
            sample_ids.append(int(row["sample_id"]))
            vectors.append(vec)

        return sample_ids, np.vstack(vectors)

    def delete_missing_paths(
        self,
        active_paths: Iterable[str | Path],
        root: str | Path | None = None,
    ) -> int:
        """Supprime par lots les samples retirés du disque (et leurs vecteurs en cascade)."""
        normalized_active = {_normalize_path(p) for p in active_paths}
        norm_root = Path(_normalize_path(root)) if root is not None else None
        rows = self.conn.execute("SELECT id, file_path FROM samples;").fetchall()
        stale_ids = [
            int(row["id"])
            for row in rows
            if (
                norm_root is None
                or Path(str(row["file_path"])).is_relative_to(norm_root)
            )
            and str(row["file_path"]) not in normalized_active
        ]
        if not stale_ids:
            return 0

        deleted = 0
        chunk_size = 500
        with self.conn:
            for start in range(0, len(stale_ids), chunk_size):
                batch = stale_ids[start : start + chunk_size]
                placeholders = ", ".join("?" for _ in batch)
                query = "DELETE FROM samples WHERE id IN (" + placeholders + ");"
                cursor = self.conn.execute(query, batch)
                deleted += int(cursor.rowcount)
        return deleted