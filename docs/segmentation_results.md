# Effet de la séparation sur la segmentation et la classification des coups

Ce document mesure ce que la séparation (Demucs) change pour l'étape suivante de
la chaîne de requête : la détection des onsets, le découpage en coups et leur
classification par règles acoustiques (branche `feature/reference-segmentation`).
Il complète `docs/separation_results.md`, qui mesure la séparation seule (SDR).

## Résumé

- La séparation abîme peu la segmentation : **F1 = 0,91** sur 1 732 onsets.
  Elle manque plus de coups (196) qu'elle n'en invente (115).
- Les faux onsets sont **concentrés** : 4 morceaux sur 50 en produisent 43 %,
  avec en tête « Arise – Run Run Run », déjà identifié par l'évaluation SDR.
- **42 % des faux onsets sont classés « kick »**, seulement 15 % « unknown » :
  la classe `UNKNOWN` ne protège pas la recherche contre les fuites.
- Sur les vrais coups, la séparation change la classe **une fois sur quatre**.
  La **snare** est la plus fragile : elle ne garde sa classe que dans 54 % des cas.
- `htdemucs_ft` ne fuit pas moins que `htdemucs` : on garde `htdemucs`.
- Aucun indice simple, calculé après la séparation, ne permet de rejeter les
  fuites sans perdre de vrais coups. Le tri relève de la **classification**.

## Protocole

### Données et configurations

- **MUSDB18**, extraits de 7 s, partie test (50 morceaux), préparés par
  `scripts/prepare_musdb.py` (voir `docs/separation_results.md`).
- **Séparation** : `htdemucs`, `device="auto"` (puce graphique `mps`),
  `shifts=0`, mode `two_stems="drums"`. Comparaison avec `htdemucs_ft`.
- **Segmentation et classification** : code de Charles tel que fusionné dans
  `main` par la PR n° 7 (`detect_onsets`, `segment_by_onsets` avec 5 ms gardées
  avant chaque onset, `classify_drum_hit`, fenêtres de moins de 80 ms après
  l'onset marquées trop courtes). Les règles de classification sont celles du
  commit `26f7edf`.

### Mesure

Pour chaque morceau, les onsets sont détectés sur la **batterie séparée** et sur
la **vraie batterie** de MUSDB18, puis associés deux à deux s'ils sont à moins de
**50 ms** (association gloutonne, la paire la plus proche d'abord) :

| Terme | Définition |
|---|---|
| onset retrouvé | présent dans les deux pistes |
| faux onset | présent seulement dans la batterie séparée (fuite ou artefact) |
| onset manqué | présent seulement dans la vraie batterie |
| précision | onsets retrouvés / onsets de la batterie séparée |
| rappel | onsets retrouvés / onsets de la vraie batterie |

**Limite importante** : la vraie batterie n'est pas annotée à la main ; ses
onsets sont détectés par la même fonction. On mesure donc **ce que la séparation
change**, pas la qualité absolue de la détection d'onsets ni de la classification.

### Reproduire

```bash
python scripts/evaluate_segmentation.py data/eval/musdb18-test --export-false
python scripts/evaluate_segmentation.py data/eval/musdb18-test --model htdemucs_ft \
    --cache workspace/evaluation/drums_estimates_ft \
    --output workspace/evaluation/segmentation_ft.csv
python scripts/analyze_leaks.py data/eval/musdb18-test
```

Les batteries séparées sont mises en cache dans `workspace/evaluation/` (ignoré
par Git) ; l'option `--export-false` écrit chaque faux onset en WAV pour l'écoute.

## Résultats globaux

| | `htdemucs` (retenu) | `htdemucs_ft` |
|---|---:|---:|
| Onsets de la vraie batterie | 1 732 | 1 732 |
| Onsets de la batterie séparée | 1 651 | 1 683 |
| Onsets retrouvés | 1 536 | 1 571 |
| Faux onsets | 115 | 112 |
| dont classés « kick » | 48 | 46 |
| Onsets manqués | 196 | 161 |
| Précision | 0,930 | 0,933 |
| Rappel | 0,887 | 0,907 |
| **F1** | **0,908** | **0,920** |
| Même classe sur les onsets retrouvés | 76,4 % | 76,6 % (*) |
| Temps de séparation | 1× | environ 4× |

(*) Mesuré avant la PR n° 7 (fenêtres sans les 5 ms avant l'onset) ; les
autres lignes ne dépendent pas de ce changement. Avant la PR n° 7, `htdemucs`
donnait 77,1 %.

`htdemucs_ft` retrouve un peu plus de coups, mais **fuit autant** (et davantage
sur Arise : 19 faux onsets contre 17), pour un calcul 4 fois plus long. Cela
confirme le choix de `htdemucs` fait sur le SDR.

## Où se trouvent les erreurs

### Onsets manqués

Ils sont répartis sur de nombreux morceaux, avec quelques cas marqués :
« Hollow Ground – Ill Fate » (22), « Forkupines – Semantics » et « The Sunshine
Garcia Band – For I Am The Moon » (13 chacun), « Buitraker – Revo X » et « Zeno –
Signs » (11 chacun). Hypothèse : la séparation atténue les coups faibles (ghost
notes, cymbales légères). C'est peu gênant pour SoundFinder, qui a besoin de
quelques coups propres par instrument, pas de tous les coups.

### Faux onsets

| Morceau | Faux onsets | Classes attribuées |
|---|---:|---|
| Arise – Run Run Run | 17 | kick 10, trop court 6, unknown 1 |
| Triviul feat. The Fiend – Widow | 14 | snare 6, unknown 6, trop court 2 |
| Tom McKenzie – Directions | 11 | kick 10, trop court 1 |
| Enda Reilly – Cur An Long Ag Seol | 8 | kick 3, hi-hat 3, trop court 2 |
| Moosmusic – Big Dummy Shake | 6 | hi-hat 3, snare 2, unknown 1 |
| Skelpolu – Resurrection | 6 | hi-hat 5, kick 1 |

Ces 4 premiers morceaux produisent 50 des 115 faux onsets (43 %), et deux
morceaux seulement (Arise, Tom McKenzie) produisent 20 des 48 faux kicks.

Classes de l'ensemble des faux onsets :

| Classe | Nombre | Part |
|---|---:|---:|
| **kick** | **48** | **41,7 %** |
| snare | 17 | 14,8 % |
| closed_hihat | 15 | 13,0 % |
| unknown | 17 | 14,8 % |
| trop court | 18 | 15,7 % |

## Effet de la séparation sur la classe des vrais coups

Pour chaque onset retrouvé, la classe obtenue sur la vraie batterie (lignes) est
comparée à celle obtenue sur la batterie séparée (colonnes) :

| vraie batterie ↓ / séparée → | kick | snare | hi-hat | unknown | trop court | Même classe |
|---|---:|---:|---:|---:|---:|---:|
| kick | **701** | 10 | 0 | 24 | 18 | 93,1 % |
| snare | 41 | **203** | 37 | 95 | 3 | **53,6 %** |
| closed_hihat | 11 | 4 | **142** | 19 | 4 | 78,9 % |
| unknown | 24 | 4 | 12 | **77** | 3 | 64,2 % |
| trop court | 44 | 0 | 2 | 8 | **50** | 48,1 % |

- Le **kick** résiste bien à la séparation (93 %).
- La **snare** est fragile : 25 % deviennent « unknown », 11 % « kick » et
  10 % « hi-hat ». La règle de la snare repose sur la **platitude du spectre en
  médium** (le « bruit » du timbre de caisse claire), que la séparation modifie.
- La **hi-hat** perd aussi un peu (79 %), surtout au profit de « unknown ».
- La ligne « trop court » ne dépend pas du timbre : une fenêtre est raccourcie
  quand l'onset suivant est proche. Comme la batterie séparée a moins d'onsets,
  ses fenêtres sont parfois plus longues et deviennent classables (souvent en
  « kick »).

## Peut-on repérer les fuites après la séparation ?

Hypothèse testée (`scripts/analyze_leaks.py`) : une fuite est un morceau d'un
autre instrument, encore présent dans le reste du morceau (mélange − batterie
séparée). Au moment d'un faux onset, la batterie séparée devrait donc ressembler
au reste du morceau. Trois indices ont été calculés sur 0,1 s après chaque onset
(1 532 onsets retrouvés, 113 faux ; 6 onsets trop proches de la fin ignorés) :

| Indice | Médiane vrais | Médiane faux | AUC |
|---|---:|---:|---:|
| `wave_corr` (ressemblance des formes d'onde) | 0,092 | 0,090 | 0,48 |
| `spectral_sim` (ressemblance des spectres) | 0,341 | 0,264 | 0,42 |
| `drums_ratio` (part d'énergie de la batterie) | 0,294 | 0,076 | 0,35 |

(AUC : 0,5 = aucun pouvoir de distinction ; un AUC de 0,35 vaut 0,65 dans
l'autre sens.)

- **L'hypothèse est rejetée** : les faux onsets ne ressemblent pas davantage au
  reste du morceau que les vrais coups ; ils lui ressemblent même un peu moins.
  Demucs déforme ce qu'il laisse passer.
- Le seul indice utile est le **niveau** : les faux onsets sont surtout des
  événements faibles. Mais le compromis reste mauvais : rejeter 26 % des faux
  onsets coûte 10 % des vrais coups.
- **Conclusion** : pas de filtre après la séparation. Le tri des faux coups doit
  se faire dans la classification.

## Effet de la PR n° 7 (5 ms gardées avant l'onset)

Les mesures ont été refaites après la fusion de la PR n° 7. La détection des
onsets n'a pas changé : précision, rappel, F1 et analyse des fuites sont
identiques au coup près. Seule la classification bouge légèrement, car chaque
fenêtre contient désormais 5 ms avant l'attaque :

| | Avant la PR n° 7 | Après |
|---|---:|---:|
| Même classe sur les onsets retrouvés | 77,1 % | 76,4 % |
| Snare : même classe | 55,3 % | 53,6 % |
| Hi-hat : même classe | 81,6 % | 78,9 % |
| Faux onsets classés kick / snare / hi-hat / unknown | 48 / 19 / 14 / 16 | 48 / 17 / 15 / 17 |

Les conclusions sont inchangées.

## Recommandations

Pour la séparation (rôle M2) :

- garder `htdemucs`, `device="auto"`, `shifts=0` ;
- ne pas ajouter de filtre anti-fuite entre la séparation et la segmentation.

Pour la classification des coups (branche `feature/reference-segmentation`) :

- **régler les seuils sur des batteries séparées**, pas sur des signaux propres :
  ce sont elles que la classification recevra ;
- **snare** : la règle de platitude du spectre en médium est trop sensible à la
  séparation ; à revoir en priorité ;
- **kick** : exiger une **attaque nette** (montée d'énergie très brève), en plus
  de l'énergie grave, pour écarter les fuites graves ;
- **niveau relatif** : écarter les coups beaucoup plus faibles que les autres
  coups du même morceau ;
- écouter les faux onsets exportés (`workspace/evaluation/false_onsets/`),
  en particulier ceux d'Arise et de Tom McKenzie, classés « kick ».

## Limites

- **Référence non annotée** : les onsets de la vraie batterie sont détectés
  automatiquement ; une erreur de détection commune aux deux pistes n'est pas vue.
- **Extraits de 7 s** et une seule base (MUSDB18, partie test).
- **Seuils de l'analyse des fuites** choisis et mesurés sur les mêmes morceaux :
  résultats exploratoires.
- **Classification par règles** : les résultats changeront avec le futur
  classifieur appris (rôle M3) ; les scripts permettront de refaire la mesure.
