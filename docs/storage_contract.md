# Contrat du module `storage` (V1 - Évolutif)

## Rôle
Persistance locale SQLite des métadonnées audio et des représentations vectorielles de la banque de samples (dimensionnée pour 10 000 samples et une recherche Top-10 sous 1 s).

## Modèle de données
- **Table `samples` :** identifiée par la clé unique `(file_path, start_sec, end_sec)` (avec `end_sec = -1.0` en interne pour un fichier complet, mappé vers `None` en Python). Stocke le chemin canonique (`Path.resolve()`), la taille, `mtime_ns`, le format, les paramètres audio, la classe instrumentale (`instrument_class`, `class_confidence`, `classifier_version`) et le statut (`indexed` ou `error`).
- **Table `sample_vectors` :** clé primaire composite `(sample_id, feature_version)` permettant de stocker en parallèle plusieurs représentations (`dsp_v1`, `embed_v1`, etc.) sous forme de `BLOB` `float32` avec suppression en cascade (`ON DELETE CASCADE`).

## API publique (`SampleDatabase`)
- `upsert_sample(record: SampleRecord) -> int` : insère ou met à jour un sample/segment et retourne son `id`.
- `get_sample_by_path(file_path, start_sec=0.0, end_sec=None) -> SampleRecord | None` : lecture rapide pour l'indexation incrémentale (`file_size`, `mtime_ns`).
- `get_samples_by_ids(sample_ids: Sequence[int]) -> list[SampleRecord]` : hydrate les résultats Top-K pour l'UI et l'export FL Studio en préservant l'ordre exact des identifiants.
- `update_classification(sample_id, instrument_class, class_confidence, classifier_version) -> None` : met à jour la prédiction ML sans redécoder l'audio.
- `upsert_vector(sample_id, vector, feature_version) -> None` : rejette les vecteurs vides ou `NaN`/`Inf` et sérialise en `float32`.
- `fetch_vectors(feature_version, instrument_class=None) -> tuple[list[int], NDArray[np.float32]]` : extrait les identifiants et la matrice `(N, dim)` des samples valides (`status='indexed'`).
- `delete_missing_paths(active_paths) -> int` : purge par lots les fichiers supprimés du disque.