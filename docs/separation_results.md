# Résultats de l'évaluation de la séparation

Ce document consigne l'évaluation chiffrée du module `separation` : comparaison
de la baseline DSP (HPSS) et du modèle pré-entraîné Demucs pour l'extraction de
la batterie. Il complète `docs/separation_contract.md`.

## Résumé

| | HPSS (baseline DSP) | Demucs (`htdemucs`) |
|---|---:|---:|
| **SDR moyen** | **1,67 dB** | **9,50 dB** |
| SDR médian | 1,35 dB | 9,44 dB |
| Écart-type | 1,71 dB | 3,95 dB |
| Minimum / maximum | −2,30 / 6,35 dB | −3,30 / 17,96 dB |
| Morceaux sous 0 dB | 5 / 50 | 1 / 50 |
| Temps moyen par extrait de 7 s | 0,8 s | 3,0 s |

- Demucs dépasse HPSS de **7,8 dB en moyenne** : son erreur est environ
  **6 fois plus faible** en énergie (10^0,78 ≈ 6).
- Demucs l'emporte sur **49 morceaux sur 50** et dépasse 10 dB sur 22 d'entre eux.
- HPSS plafonne autour de 1 à 2 dB : il sépare les sons brefs des sons tenus, pas
  la batterie du reste (la voix, par exemple, se répartit entre ses deux pistes).

**Conclusion : Demucs (`htdemucs`, mode `two_stems="drums"`) est retenu comme
méthode de séparation de la V1. HPSS est conservé comme baseline de comparaison.**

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
| Demucs | modèle `htdemucs`, `shifts=1`, processeur (CPU) | `drums` |

### Matériel

MacBook Air (Apple Silicon), calcul sur le processeur, Python 3.11.

### Reproduire

```bash
python -m pip install -e ".[dev,demucs,eval]"   # ffmpeg requis (brew install ffmpeg)
python scripts/prepare_musdb.py                  # écrit data/eval/musdb18-test/
python scripts/evaluate_separation.py data/eval/musdb18-test
```

Les résultats détaillés sont écrits dans `workspace/evaluation/separation.csv`
(ignoré par Git) ; le tableau complet figure en annexe de ce document.

## Analyse du cas d'échec : « Arise – Run Run Run »

C'est le seul morceau où Demucs obtient un SDR négatif (−3,30 dB), et le seul où
il fait moins bien que HPSS (−1,67 dB).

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

## Limites

- **Extraits de 7 s** : des morceaux complets peuvent donner des scores un peu
  différents.
- **SDR simple** : les publications plus anciennes utilisent une autre variante
  (BSS Eval) ; les valeurs ne se comparent pas directement à la littérature.
- **Un seul réglage par méthode** (`margin=1` pour HPSS, `shifts=1` pour Demucs).
- **Temps de calcul** : sur ces extraits courts, Demucs prend environ 0,43 fois la
  durée de l'audio, contre 0,29 fois sur un extrait de 36 s ; une partie du temps
  de traitement est fixe, quelle que soit la durée.

## Annexe : résultats par morceau

| Morceau | HPSS (dB) | Demucs (dB) | Écart (dB) |
|---|---:|---:|---:|
| AM Contra - Heart Peripheral | 1,63 | 7,64 | 6,01 |
| Al James - Schoolboy Facination | −1,52 | 6,48 | 8,00 |
| Angels In Amplifiers - I'm Alright | 1,30 | 6,04 | 4,74 |
| Arise - Run Run Run | −1,67 | −3,30 | −1,63 |
| BKS - Bulldozer | 3,64 | 9,46 | 5,82 |
| BKS - Too Much | 1,34 | 10,04 | 8,70 |
| Ben Carrigan - We'll Talk About It All Tonight | 2,57 | 9,51 | 6,94 |
| Bobby Nobody - Stitch Up | 1,02 | 6,46 | 5,44 |
| Buitraker - Revo X | 0,71 | 13,62 | 12,91 |
| Carlos Gonzalez - A Place For Us | 1,07 | 5,34 | 4,27 |
| Cristina Vane - So Easy | 6,35 | 14,46 | 8,11 |
| Detsky Sad - Walkie Talkie | 4,33 | 9,51 | 5,18 |
| Enda Reilly - Cur An Long Ag Seol | 0,64 | 13,65 | 13,01 |
| Forkupines - Semantics | 2,05 | 10,51 | 8,46 |
| Georgia Wonder - Siren | 2,90 | 10,06 | 7,16 |
| Girls Under Glass - We Feel Alright | 0,12 | 7,29 | 7,17 |
| Hollow Ground - Ill Fate | 0,87 | 6,42 | 5,55 |
| James Elder & Mark M Thompson - The English Actor | −2,30 | 7,15 | 9,45 |
| Juliet's Rescue - Heartbeats | 3,49 | 17,96 | 14,47 |
| Little Chicago's Finest - My Own | 3,19 | 13,78 | 10,59 |
| Louis Cressy Band - Good Time | 2,13 | 8,25 | 6,12 |
| Lyndsey Ollard - Catching Up | 2,45 | 8,86 | 6,41 |
| M.E.R.C. Music - Knockout | 1,21 | 8,83 | 7,62 |
| Moosmusic - Big Dummy Shake | 1,11 | 11,13 | 10,02 |
| Motor Tapes - Shore | 1,36 | 10,05 | 8,69 |
| Mu - Too Bright | 5,23 | 16,45 | 11,22 |
| Nerve 9 - Pray For The Rain | 3,07 | 12,84 | 9,77 |
| PR - Happy Daze | 4,76 | 17,26 | 12,50 |
| PR - Oh No | 2,63 | 7,50 | 4,87 |
| Punkdisco - Oral Hygiene | 1,87 | 3,25 | 1,38 |
| Raft Monk - Tiring | 0,44 | 7,93 | 7,49 |
| Sambasevam Shanmugam - Kaathaadi | 3,43 | 15,92 | 12,49 |
| Secretariat - Borderline | −0,67 | 4,94 | 5,61 |
| Secretariat - Over The Top | 1,28 | 8,84 | 7,56 |
| Side Effects Project - Sing With Me | 2,43 | 13,84 | 11,41 |
| Signe Jakobsen - What Have You Done To Me | −0,55 | 4,37 | 4,92 |
| Skelpolu - Resurrection | 1,81 | 10,28 | 8,47 |
| Speak Softly - Broken Man | 1,67 | 8,55 | 6,88 |
| Speak Softly - Like Horses | 1,36 | 6,91 | 5,55 |
| The Doppler Shift - Atrophy | 0,66 | 10,57 | 9,91 |
| The Easton Ellises (Baumi) - SDRNR | 0,86 | 10,02 | 9,16 |
| The Easton Ellises - Falcon 69 | 2,05 | 9,29 | 7,24 |
| The Long Wait - Dark Horses | 0,65 | 8,00 | 7,35 |
| The Mountaineering Club - Mallory | 0,53 | 11,87 | 11,34 |
| The Sunshine Garcia Band - For I Am The Moon | 0,18 | 10,72 | 10,54 |
| Timboz - Pony | 0,72 | 4,27 | 3,55 |
| Tom McKenzie - Directions | 4,06 | 14,96 | 10,90 |
| Triviul feat. The Fiend - Widow | 0,89 | 5,45 | 4,56 |
| We Fell From The Sky - Not You | 3,09 | 12,46 | 9,37 |
| Zeno - Signs | 1,09 | 9,42 | 8,33 |
