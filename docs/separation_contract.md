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

## Réglages par défaut de `DemucsSeparator`

| Paramètre | Défaut | Raison |
|-----------|--------|--------|
| `model_name` | `htdemucs` | même qualité moyenne que `htdemucs_ft` sur MUSDB18, 4 fois plus rapide |
| `device` | `auto` | carte NVIDIA (`cuda`), sinon puce graphique du Mac (`mps`), sinon processeur ; résultats identiques, seul le temps change |
| `shifts` | `0` | résultats **reproductibles** : avec `shifts=1`, Demucs décale le morceau au hasard et deux analyses peuvent différer de plusieurs dB |

## Utilisation par les modules suivants

```python
from soundfinder.separation import DemucsSeparator, load_track

samples, sample_rate = load_track("data/tracks/morceau.mp3")
stems = DemucsSeparator(two_stems="drums").separate(samples, sample_rate)
drums = next(stem for stem in stems if stem.name == "drums")

mono = drums.samples.mean(axis=0)                 # si l'analyse se fait en mono
instant = index_echantillon / drums.sample_rate   # position en secondes
```

La segmentation et la classification des coups (fusionnées par la PR n° 7)
consomment directement cette piste :

```python
from soundfinder.classification import classify_and_subtract_hihats
from soundfinder.separation import detect_and_segment

segments = detect_and_segment(drums.samples, drums.sample_rate)
analyses = classify_and_subtract_hihats(segments)
```

Le format de leurs sorties (`AudioSegment`, `DrumHitAnalysis`, catalogue
`one_shots.csv`) relève de leur propre contrat.

**Point d'attention pour ces modules** : Demucs laisse parfois fuir dans la
piste `drums` des instruments joués en rythme (basse, guitare, synthé). Sur
MUSDB18, environ 7 % des coups détectés dans la batterie séparée sont des
fuites, dont 42 % sont classés « kick » par les règles actuelles. Les détails et
les recommandations sont dans `docs/segmentation_results.md`.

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

## Qualité et performances mesurées

### Qualité (MUSDB18, 50 extraits de test de 7 s)

| Méthode | SDR moyen de la batterie |
|---------|--------------------------|
| HPSS (baseline) | 1,67 dB |
| Demucs `htdemucs`, réglages par défaut | **9,53 dB** |

Détails, cas d'échec et comparaison des configurations : `docs/separation_results.md`.

### Temps et mémoire (MacBook Air, Apple Silicon)

Morceau de 36,1 s, Demucs en mode `two_stems="drums"`, mesuré avec
`/usr/bin/time -l` :

| Matériel | Séparation seule | Total (avec chargement du modèle) | Mémoire max (RSS) | Empreinte mémoire max |
|----------|-----------------:|----------------------------------:|------------------:|----------------------:|
| puce graphique (`mps`) | 4,3 s | 6,8 s | 1,1 Go | 2,0 Go |
| processeur (`cpu`) | 10,0 s | 11,9 s | 1,8 Go | 0,9 Go |

- **Temps** : 0,12 s de calcul par seconde de musique sur `mps`, 0,28 s sur le
  processeur. Pour les 30 s d'audio du System Design, la séparation prend
  environ 4 s (`mps`) ou 8 s (processeur), pour un budget de 60 s.
- **Mémoire** : sous 2 Go dans les deux cas, pour un objectif de 4 Go. Sur
  `mps`, l'empreinte inclut la mémoire de la puce graphique, partagée avec le
  processeur sur Apple Silicon.
- Extraits de 7 s de MUSDB18 (moyenne sur 50) : 1,2 s sur `mps`, 3,0 s sur le
  processeur.

**À mesurer** : un PC Windows sans carte NVIDIA (cible prioritaire du System
Design), et un morceau complet de 3 à 4 minutes.
