# Contrat du module `separation`

Ce document décrit ce que le module `soundfinder.separation` reçoit et renvoie.
Il sert de référence aux modules qui utilisent sa sortie (segmentation,
classification des coups, features).

## Rôle

Extraire d'un morceau mixé la piste d'un instrument, en priorité la batterie
(MVP : `drums` / `no_drums`). La séparation ne découpe pas le temps : elle
renvoie des pistes complètes, de la même durée que le morceau.

## Entrée : `Separator.separate(samples, sample_rate)`

| Paramètre     | Type          | Contraintes                                                        |
|---------------|---------------|--------------------------------------------------------------------|
| `samples`     | `np.ndarray`  | forme `(n,)` (mono) ou `(canaux, n)` ; non vide ; sans NaN ni infini |
| `sample_rate` | `int`         | strictement positif (Hz)                                           |

Le signal est converti en `float32` de forme `(canaux, n)` avant la séparation.
Toute entrée invalide lève `SeparationError`.

## Sortie : `list[Stem]`

```python
@dataclass(frozen=True)
class Stem:
    name: str             # nom de la source, voir tableau ci-dessous
    samples: np.ndarray   # float32, forme (canaux, n)
    sample_rate: int      # Hz
```

Propriétés : `stem.channels` (nombre de canaux), `stem.duration` (secondes).

| Méthode                                   | Sources renvoyées                        | Canaux et fréquence             |
|-------------------------------------------|------------------------------------------|---------------------------------|
| `HPSSSeparator(margin, kernel_size)`      | `harmonic`, `percussive`                 | identiques à l'entrée           |
| `DemucsSeparator()`                       | `drums`, `bass`, `other`, `vocals`       | toujours stéréo, 44 100 Hz      |
| `DemucsSeparator(two_stems="drums")`      | `drums`, `no_drums`                      | toujours stéréo, 44 100 Hz      |

`no_drums` est la somme des trois autres sources. La méthode de référence pour
la V1 est **Demucs en mode `two_stems="drums"`** ; HPSS est une baseline de
comparaison (il ne sépare pas par instrument : la voix se répartit dans les deux
pistes).

## Utilisation par les modules suivants

```python
from soundfinder.separation import DemucsSeparator, load_track

samples, sample_rate = load_track("data/tracks/morceau.mp3")
stems = DemucsSeparator(two_stems="drums").separate(samples, sample_rate)
drums = next(stem for stem in stems if stem.name == "drums")

mono = drums.samples.mean(axis=0)           # si l'analyse se fait en mono
instant = index_echantillon / drums.sample_rate   # position en secondes
```

**Format de sortie proposé pour la segmentation et la classification des coups**
(à valider avec le responsable de ce module) : une liste de coups, chacun avec
`start_sec`, `end_sec`, `instrument_class` (`kick`, `snare`, `hihat`...) et
`class_confidence`. Ce sont les colonnes de la table `samples` du module
`storage`, ce qui permet d'enregistrer les coups sans conversion.

## Entrées / sorties de fichiers

- `load_track(path)` charge un morceau **sans limite de durée et en conservant
  ses canaux et sa fréquence**. Fichier absent : `FileNotFoundError` ; fichier
  illisible : `SeparationError`. **Provisoire** : sera remplacé par le décodeur
  commun du module `audio` lorsqu'il acceptera la stéréo et les morceaux longs.
- `save_stems(stems, dossier)` écrit chaque source dans `dossier/<nom>.wav`.
- Les morceaux vont dans `data/`, les sorties dans `workspace/` (ignorés par Git).

## Dépendances

- Obligatoires : `numpy`, `librosa`, `soundfile`.
- Optionnelle : `demucs` (installe PyTorch) : `pip install -e ".[dev,demucs]"`.
  Sans elle, `DemucsSeparator` lève `SeparationError` avec la commande à lancer.
- Le modèle `htdemucs` (environ 84 Mo) est téléchargé depuis Hugging Face lors
  de la première utilisation, puis gardé en cache.

## Performances mesurées

Extrait de 36,1 s, processeur d'un MacBook Air : Demucs 10,4 s, HPSS 3,9 s.
Le System Design prévoit 60 s pour l'analyse complète de 30 s d'audio.
Extraits de 7 s de MUSDB18 (moyenne sur 50) : Demucs 1,2 s sur la puce graphique
(`mps`), 3,0 s sur le processeur.


### Réglages par défaut de `DemucsSeparator`

| Paramètre | Défaut | Raison |
|-----------|--------|--------|
| `model_name` | `htdemucs` | même qualité moyenne que `htdemucs_ft` sur MUSDB18, 4 fois plus rapide |
| `device` | `auto` | carte NVIDIA (`cuda`), sinon puce graphique du Mac (`mps`), sinon processeur ; résultats identiques, seul le temps change |
| `shifts` | `0` | résultats **reproductibles** : avec `shifts=1`, Demucs décale le morceau au hasard et deux analyses peuvent différer de plusieurs dB |