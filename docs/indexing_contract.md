# Contrat du module `indexing` (V1)

## Rôle
Scanner récursivement une banque locale de samples (WAV/MP3, durée <= 4,0 s) en lecture seule, orchestrer le décodage, l'extraction de vecteurs et la classification, puis persister les résultats dans `SampleDatabase`.

## Initialisation (`LibraryIndexer`)
- `LibraryIndexer(db, decoder, encoder, classifier=None)` :
  - `db` (`SampleDatabase`) : **obligatoire**.
  - `decoder` (`AudioDecoder`) : **obligatoire** (aucun bouchon par défaut en production ; compatible avec `soundfinder.audio.load_audio`).
  - `encoder` (`FeatureEncoder`) : **obligatoire** (aucun bouchon par défaut en production).
  - `classifier` (`InstrumentClassifier | None`) : **optionnel** (défaut `None`).
  - Des bouchons déterministes (`stub_load_audio`, `stub_encode`, `stub_classify`) sont fournis dans `soundfinder.indexing.contracts` pour les tests unitaires uniquement.

## Interfaces attendues des autres modules (`contracts.py`)
- **Membre 1 (`AudioDecoder`) :** `Callable[[str | Path], AudioData]` (`AudioData(samples, sample_rate)` avec propriété `.duration`).
- **Membre 4 (`FeatureEncoder`) :** `Callable[[AudioData], NDArray[np.float32]]`.
- **Membre 3 (`InstrumentClassifier`, optionnel) :** `Callable[[AudioData, NDArray[np.float32]], InstrumentPrediction]`.

## Entrées et sorties (`LibraryIndexer.index_directory`)
- **Entrées :** dossier racine (`root_dir`), `feature_version` (défaut `"dsp_v1"`), `force_reindex`, `cleanup_missing` (purgeant uniquement les fichiers manquants situés sous `root_dir`) et `progress_callback(current, total, path)`.
- **Sortie :** `IndexingReport(scanned, indexed, skipped, errors, deleted)`.
- **Gestion d'erreurs :** tout fichier corrompu, non conforme (MP3 non-CBR 320 kb/s) ou dépassant 4,0 s est enregistré avec `status="error"` et `error_message` sans interrompre le scan.