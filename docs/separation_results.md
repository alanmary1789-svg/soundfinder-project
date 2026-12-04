# Résultats de l'évaluation de la séparation

Ce document consigne l'évaluation chiffrée du module `separation` : comparaison
de la baseline DSP (HPSS) et du modèle pré-entraîné Demucs pour l'extraction de
la batterie. Il complète `docs/separation_contract.md`.

## Résumé

Première évaluation (Demucs sur le processeur, `shifts=1`) :

| | HPSS (baseline DSP) | Demucs (`htdemucs`) |
|---|---:|---:|
| **SDR moyen** | **1,67 dB** | **9,50 dB** |
| SDR médian | 1,35 dB | 9,44 dB |
| Écart-type | 1,71 dB | 3,95 dB |
| Minimum / maximum | −2,30 / 6,35 dB | −3,30 / 17,96 dB |
| Morceaux sous 0 dB | 5 / 50 | 1 / 50 |
| Temps moyen par extrait de 7 s | 0,8 s | 3,0 s |

Configuration finale retenue (`htdemucs`, puce graphique, `shifts=0`) :
**9,53 dB** de SDR moyen, **1,2 s** par extrait de 7 s, résultats reproductibles
(voir « Choix de la configuration de Demucs »).

- Demucs dépasse HPSS de **7,8 dB en moyenne** : son erreur est environ
  **6 fois plus faible** en énergie (10^0,78 ≈ 6).
- Demucs l'emporte sur **49 morceaux sur 50** et dépasse 10 dB sur 22 d'entre eux.
- HPSS plafonne autour de 1 à 2 dB : il sépare les sons brefs des sons tenus, pas
  la batterie du reste (la voix, par exemple, se répartit entre ses deux pistes).

**Conclusion : Demucs (`htdemucs`, mode `two_stems="drums"`, `shifts=0`,
`device="auto"`) est retenu comme méthode de séparation de la V1. HPSS est
conservé comme baseline de comparaison.**

## Protocole

### Données

- **MUSDB18**, version d'extraits de 7 s (`musdb`, téléchargement automatique,
  environ 140 Mo), **partie test uniquement : 50 morceaux**.
- La partie *train* est exclue : `htdemucs` a été entraîné dessus, l'évaluer sur
  ces morceaux surestimerait ses performances.
- Pour chaque morceau : le mélange (`mixture.wav`) et la vraie piste batterie
  (`drums.wav`), stéréo, 44,1 kHz. Les 50 extraits contiennent de la batterie
  (aucun n'est écarté par le seuil de silence du script de préparation).

### Mesure

SDR (*Signal-to-Distortion Ratio*) en décibels, dans sa version simple, celle
des compétitions de séparation récentes :

```text
SDR = 10 · log10( Σ s² / Σ (s − ŝ)² )
```

où `s` est la vraie batterie et `ŝ` la batterie estimée. À 0 dB, l'erreur est
aussi forte que la batterie elle-même (c'est le score d'une estimation
silencieuse) ; à +10 dB, elle est 10 fois plus faible. Avant la mesure,
l'estimation est ramenée au format de la référence (fréquence, canaux, longueur)
par `separation.evaluation.align`.

### Méthodes comparées

| Méthode | Réglages | Piste utilisée comme « batterie » |
|---|---|---|
| HPSS | `margin=1.0`, `kernel_size=31` | `percussive` |
| Demucs | modèle `htdemucs`, `shifts=1`, processeur (première évaluation) | `drums` |

Les variantes de Demucs (matériel, `shifts`, modèle `htdemucs_ft`) sont comparées
dans la section « Choix de la configuration de Demucs ».

### Matériel

MacBook Air (Apple Silicon), Python 3.11 ; calcul sur le processeur (CPU) ou sur
la puce graphique (`mps`) selon les essais.

### Reproduire

```bash
python -m pip install -e ".[dev,demucs,eval]"   # ffmpeg requis (brew install ffmpeg)
python scripts/prepare_musdb.py                  # écrit data/eval/musdb18-test/
python scripts/evaluate_separation.py data/eval/musdb18-test   # device auto, shifts=0

# Variantes comparées
python scripts/evaluate_separation.py data/eval/musdb18-test --methods demucs --device cpu --shifts 1
python scripts/evaluate_separation.py data/eval/musdb18-test --methods demucs --model htdemucs_ft
```

Les résultats détaillés sont écrits dans `workspace/evaluation/separation.csv`
(option `--output` pour en changer), un dossier ignoré par Git. Le tableau complet
figure en annexe.

## Analyse du cas d'échec : « Arise – Run Run Run »

C'est le seul morceau où Demucs obtient un SDR négatif (−3,30 dB lors de la
première évaluation, −3,34 dB avec la configuration finale), et le seul où il fait
moins bien que HPSS (−1,67 dB).

**Mesure des niveaux (RMS)** entre la vraie batterie et la batterie estimée :

| | RMS |
|---|---:|
| Batterie de référence | 0,0593 |
| Batterie estimée par Demucs | 0,1026 |
| Erreur (référence − estimation) | 0,0856 |

L'estimation est 1,7 fois plus forte que la référence (3 fois plus d'énergie), et
l'erreur dépasse la batterie elle-même, d'où le SDR négatif. L'énergie en trop
(0,1026² − 0,0593² ≈ 0,0070) correspond presque exactement à l'énergie de
l'erreur (0,0856² ≈ 0,0073) : **la vraie batterie est conservée, mais un autre son
s'y ajoute**, avec une énergie environ deux fois supérieure à celle de la batterie.

**Origine de la fuite** (part de chaque vraie piste de MUSDB retrouvée dans la
batterie estimée, par projection de l'erreur sur chaque source) :

| Source | Part retrouvée dans la batterie estimée |
|---|---:|
| basse | 3,7 % |
| voix | 3,0 % |
| **other** (guitares, claviers, synthés…) | **74,6 %** |

**Les trois quarts de la piste « other » ont fui dans la batterie**, alors que la
basse et la voix sont correctement écartées. À l'écoute, cette piste contient des
instruments joués **en rythme avec la batterie** (attaques brèves, synchronisées
sur le tempo), sans être des percussions. Le modèle confond ces attaques
synchronisées avec des coups de batterie : c'est une version atténuée du défaut
de HPSS, qui range dans la partie percussive tout ce qui est bref.

**Conséquence pour la suite de la chaîne** : des sons rythmiques non percussifs
peuvent se retrouver dans la piste `drums`. La détection d'onsets y trouvera alors
des « coups » supplémentaires ; la classification des coups (kick, snare,
hi-hat…) doit donc pouvoir **rejeter** les événements qui ne sont pas de la
batterie (classe « autre » ou seuil de confiance).

## Choix de la configuration de Demucs

### Comparaison des configurations

| Modèle | Matériel | `shifts` | SDR moyen | SDR médian | Temps par extrait de 7 s |
|---|---|---:|---:|---:|---:|
| `htdemucs` | processeur | 1 | 9,50 dB | 9,44 dB | 3,0 s |
| `htdemucs` | puce graphique (`mps`) | 1 | 9,38 dB | – | 1,2 s |
| **`htdemucs`** | **puce graphique (`mps`)** | **0** | **9,53 dB** | **9,46 dB** | **1,2 s** |
| `htdemucs_ft` | puce graphique (`mps`) | 0 | 9,54 dB | 9,77 dB | 4,8 s |

### Reproductibilité : le paramètre `shifts`

Avec `shifts=1` (valeur par défaut de Demucs), le modèle décale le morceau d'une
durée aléatoire (entre 0 et 0,5 s) avant la séparation, puis recale le résultat :
deux exécutions identiques ne donnent pas le même score. Le morceau
« Sambasevam Shanmugam – Kaathaadi », séparé 3 fois dans chaque configuration :

| Matériel | `shifts` | Exécution 1 | Exécution 2 | Exécution 3 |
|---|---:|---:|---:|---:|
| processeur | 0 | 15,65 | 15,65 | 15,65 |
| processeur | 1 | 12,34 | 15,02 | 11,83 |
| puce graphique (`mps`) | 0 | 15,65 | 15,65 | 15,65 |
| puce graphique (`mps`) | 1 | 16,44 | 15,15 | 15,56 |

- Avec `shifts=1`, le score de ce morceau varie de **11,8 à 16,4 dB** selon
  l'exécution : un seul décalage aléatoire n'améliore rien en moyenne, il ajoute
  du bruit. Pour SoundFinder, la même recherche pourrait renvoyer des résultats
  différents d'une fois à l'autre.
- Avec `shifts=0`, les résultats sont **strictement reproductibles**, et le score
  moyen est même légèrement meilleur (9,53 dB).
- À `shifts=0`, la **puce graphique et le processeur donnent exactement le même
  résultat** (15,65 dB) : le choix du matériel ne change que le temps de calcul
  (2,5 fois plus rapide avec `mps`).

### Modèle affiné `htdemucs_ft`

`htdemucs_ft` est une version affinée du modèle : un réseau spécialisé par source
(4 modèles de 84 Mo au lieu d'un seul).

- Il fait un peu mieux sur **39 morceaux sur 50**, de +0,2 dB en général
  (médiane 9,77 dB contre 9,46 dB) et de +1,1 dB au mieux.
- Il chute nettement sur deux morceaux : −5,4 dB sur « Kaathaadi » et −3,9 dB sur
  « PR – Happy Daze ».
- Au final, la **moyenne est identique** (+0,01 dB) pour un calcul **4 fois plus
  long**.

Le System Design donne la priorité à Windows, où la puce graphique `mps`
n'existe pas : sans carte NVIDIA, le calcul se fait sur le processeur. À 3,0 s
par extrait de 7 s pour `htdemucs`, l'estimation pour `htdemucs_ft` est d'environ
12 s, soit près de 51 s pour 30 s de musique, presque tout le budget de 60 s du
System Design pour la seule séparation.

### Configuration retenue

| Paramètre | Valeur | Raison |
|---|---|---|
| `model_name` | `htdemucs` | même qualité moyenne que `htdemucs_ft`, 4 fois plus rapide |
| `device` | `auto` | `cuda`, sinon `mps`, sinon processeur : même résultat, temps minimal |
| `shifts` | `0` | résultats reproductibles |

Ce sont les valeurs par défaut de `DemucsSeparator` et des scripts.

## Limites

- **Extraits de 7 s** : des morceaux complets peuvent donner des scores un peu
  différents.
- **SDR simple** : les publications plus anciennes utilisent une autre variante
  (BSS Eval) ; les valeurs ne se comparent pas directement à la littérature.
- **Un seul réglage pour HPSS** (`margin=1`).
- **L'analyse du cas d'échec et le tableau en annexe** proviennent de la première
  évaluation (processeur, `shifts=1`) ; la configuration finale donne des scores
  très proches (colonne de droite de l'annexe) et la même conclusion.
- **Temps de calcul** : sur ces extraits courts, Demucs prend environ 0,43 fois la
  durée de l'audio, contre 0,29 fois sur un extrait de 36 s ; une partie du temps
  de traitement est fixe, quelle que soit la durée.

## Annexe : résultats par morceau

Première évaluation (processeur, `shifts=1`) et configuration finale (`mps`, `shifts=0`).

| Morceau | HPSS (dB) | Demucs (dB) | Écart (dB) | Demucs final (dB) |
|---|---:|---:|---:|---:|
| AM Contra - Heart Peripheral | 1,63 | 7,64 | 6,01 | 7,38 |
| Al James - Schoolboy Facination | −1,52 | 6,48 | 8,00 | 6,50 |
| Angels In Amplifiers - I'm Alright | 1,30 | 6,04 | 4,74 | 6,10 |
| Arise - Run Run Run | −1,67 | −3,30 | −1,63 | −3,34 |
| BKS - Bulldozer | 3,64 | 9,46 | 5,82 | 9,47 |
| BKS - Too Much | 1,34 | 10,04 | 8,70 | 10,06 |
| Ben Carrigan - We'll Talk About It All Tonight | 2,57 | 9,51 | 6,94 | 9,67 |
| Bobby Nobody - Stitch Up | 1,02 | 6,46 | 5,44 | 6,42 |
| Buitraker - Revo X | 0,71 | 13,62 | 12,91 | 13,59 |
| Carlos Gonzalez - A Place For Us | 1,07 | 5,34 | 4,27 | 5,42 |
| Cristina Vane - So Easy | 6,35 | 14,46 | 8,11 | 14,36 |
| Detsky Sad - Walkie Talkie | 4,33 | 9,51 | 5,18 | 9,57 |
| Enda Reilly - Cur An Long Ag Seol | 0,64 | 13,65 | 13,01 | 13,53 |
| Forkupines - Semantics | 2,05 | 10,51 | 8,46 | 10,51 |
| Georgia Wonder - Siren | 2,90 | 10,06 | 7,16 | 10,16 |
| Girls Under Glass - We Feel Alright | 0,12 | 7,29 | 7,17 | 7,52 |
| Hollow Ground - Ill Fate | 0,87 | 6,42 | 5,55 | 6,37 |
| James Elder & Mark M Thompson - The English Actor | −2,30 | 7,15 | 9,45 | 7,11 |
| Juliet's Rescue - Heartbeats | 3,49 | 17,96 | 14,47 | 17,97 |
| Little Chicago's Finest - My Own | 3,19 | 13,78 | 10,59 | 13,81 |
| Louis Cressy Band - Good Time | 2,13 | 8,25 | 6,12 | 8,27 |
| Lyndsey Ollard - Catching Up | 2,45 | 8,86 | 6,41 | 8,84 |
| M.E.R.C. Music - Knockout | 1,21 | 8,83 | 7,62 | 9,15 |
| Moosmusic - Big Dummy Shake | 1,11 | 11,13 | 10,02 | 11,14 |
| Motor Tapes - Shore | 1,36 | 10,05 | 8,69 | 9,94 |
| Mu - Too Bright | 5,23 | 16,45 | 11,22 | 16,45 |
| Nerve 9 - Pray For The Rain | 3,07 | 12,84 | 9,77 | 12,89 |
| PR - Happy Daze | 4,76 | 17,26 | 12,50 | 17,56 |
| PR - Oh No | 2,63 | 7,50 | 4,87 | 7,50 |
| Punkdisco - Oral Hygiene | 1,87 | 3,25 | 1,38 | 3,56 |
| Raft Monk - Tiring | 0,44 | 7,93 | 7,49 | 7,94 |
| Sambasevam Shanmugam - Kaathaadi | 3,43 | 15,92 | 12,49 | 15,65 |
| Secretariat - Borderline | −0,67 | 4,94 | 5,61 | 5,11 |
| Secretariat - Over The Top | 1,28 | 8,84 | 7,56 | 8,81 |
| Side Effects Project - Sing With Me | 2,43 | 13,84 | 11,41 | 13,85 |
| Signe Jakobsen - What Have You Done To Me | −0,55 | 4,37 | 4,92 | 4,31 |
| Skelpolu - Resurrection | 1,81 | 10,28 | 8,47 | 10,24 |
| Speak Softly - Broken Man | 1,67 | 8,55 | 6,88 | 8,88 |
| Speak Softly - Like Horses | 1,36 | 6,91 | 5,55 | 6,70 |
| The Doppler Shift - Atrophy | 0,66 | 10,57 | 9,91 | 10,50 |
| The Easton Ellises (Baumi) - SDRNR | 0,86 | 10,02 | 9,16 | 10,08 |
| The Easton Ellises - Falcon 69 | 2,05 | 9,29 | 7,24 | 9,37 |
| The Long Wait - Dark Horses | 0,65 | 8,00 | 7,35 | 7,84 |
| The Mountaineering Club - Mallory | 0,53 | 11,87 | 11,34 | 11,97 |
| The Sunshine Garcia Band - For I Am The Moon | 0,18 | 10,72 | 10,54 | 10,92 |
| Timboz - Pony | 0,72 | 4,27 | 3,55 | 4,26 |
| Tom McKenzie - Directions | 4,06 | 14,96 | 10,90 | 15,10 |
| Triviul feat. The Fiend - Widow | 0,89 | 5,45 | 4,56 | 5,48 |
| We Fell From The Sky - Not You | 3,09 | 12,46 | 9,37 | 12,45 |
| Zeno - Signs | 1,09 | 9,42 | 8,33 | 9,44 |
