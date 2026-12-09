# Répartition des rôles — SoundFinder V1

Ce document fixe qui est responsable de chaque module et de chaque livrable de la V1.
Il complète la fiche d'organisation V1 et la remplace sur les points où les rôles ont
été échangés. Répartition validée par Alan et Charles le 7 décembre 2026 ; les autres
membres la valident en relisant la Pull Request qui ajoute ce fichier.

## Membres

| Membre | Compte GitHub | Rôle principal |
|---|---|---|
| Alan Mary | `alanmary1789-svg` | M2 : séparation de sources ; décodage du morceau de référence ; M4 avec Charles |
| Charles Bouzou | `ChaBou13` | M1 : décodage des samples ; segmentation et classification des coups de batterie ; M4 avec Alan |
| Guillaume Surleau | `gui2L` | M5 : stockage, indexation, orchestration et interface |
| Hugo | `PePiou` | M3 : à confirmer |
| Exodus Soenen | `soenenexodus-create` | à désigner |

- **M3** : classification apprise et protocole ML (dataset, baseline, matrice de
  confusion). Hugo, à confirmer.
- **M4** : features, embeddings et recherche par similarité (Top-K, Precision@5,
  nDCG@5). Partagé entre Alan et Charles, par fichier (voir le tableau ci-dessous).

## Écarts avec la fiche d'organisation V1

- **Segmentation** : prévue pour M2 (Alan), elle est prise en charge par Charles, qui
  l'a développée avec la classification des coups de batterie (PR n° 7).
- **Décodage du morceau de référence** : prévu pour M1 (Charles), il est pris en charge
  par Alan, qui en a écrit la version provisoire (`load_track`) pour la séparation.
  Le décodeur des samples reste à Charles jusqu'à sa fusion, puis le module `audio/`
  passe à Alan.
- **M4** : partagé entre Alan et Charles ; Charles prend la baseline DSP, qui prolonge
  les descripteurs de ses règles de batterie.
- Les autres rôles sont inchangés.

## Responsabilités par module et par livrable

Chaque livrable a son Issue GitHub, qui précise l'objectif, les entrées et sorties et
les critères d'acceptation. Liste complète :
https://github.com/alanmary1789-svg/soundfinder-project/issues

| Module / livrable | Responsable | Appui | État au 9 décembre | Issue |
|---|---|---|---|---|
| `audio/` : décodeur des samples | Charles | Alan (relecture) | prêt, non fusionné (`feature/audio`) | [#11](https://github.com/alanmary1789-svg/soundfinder-project/issues/11) |
| `audio/` : morceau de référence | Alan | Guillaume (format `AudioData` de l'indexeur) | `load_track` provisoire dans `separation/io.py` | [#12](https://github.com/alanmary1789-svg/soundfinder-project/issues/12) |
| `separation/` : HPSS, Demucs, évaluation | Alan | — | fusionné et évalué (PR n° 2 et 3) ; temps sur Windows et morceau complet à mesurer | [#13](https://github.com/alanmary1789-svg/soundfinder-project/issues/13) |
| `segmentation/` : onsets, découpage, soustraction de la hi-hat | Charles | Alan (mesures) | fusionné (PR n° 7), rangé dans `separation/` | [#14](https://github.com/alanmary1789-svg/soundfinder-project/issues/14) |
| `classification/` : règles de batterie | Charles | Alan (mesures) | fusionné (PR n° 7) ; s'arrête sans hi-hat isolée ; seuils à régler | [#15](https://github.com/alanmary1789-svg/soundfinder-project/issues/15), [#16](https://github.com/alanmary1789-svg/soundfinder-project/issues/16) |
| Classifieur appris (phase 6) | M3 (Hugo, à confirmer) | Charles | non commencé | [#17](https://github.com/alanmary1789-svg/soundfinder-project/issues/17) |
| `features/base.py` : contrat commun des encodeurs | Alan et Charles | — | non commencé | [#18](https://github.com/alanmary1789-svg/soundfinder-project/issues/18) et ses sous-Issues |
| `features/dsp.py` : baseline DSP `dsp_v1` | Charles | Alan (mesures) | non commencé | [#18](https://github.com/alanmary1789-svg/soundfinder-project/issues/18) et ses sous-Issues |
| `features/embeddings.py` : embedding pré-entraîné `embed_v1` | Alan | — | non commencé | [#18](https://github.com/alanmary1789-svg/soundfinder-project/issues/18) et ses sous-Issues |
| `similarity/` : moteur Top-K et benchmark | Alan | Charles (relecture) | non commencé | [#18](https://github.com/alanmary1789-svg/soundfinder-project/issues/18) et ses sous-Issues |
| Évaluation de la recherche (Precision@5, nDCG@5) | Alan | Charles (annotations) | non commencé | [#18](https://github.com/alanmary1789-svg/soundfinder-project/issues/18) et ses sous-Issues |
| `storage/`, `indexing/` | Guillaume | Alan (décodeur) | fusionné (PR n° 4, 5 et 6) ; bouchons à remplacer | [#19](https://github.com/alanmary1789-svg/soundfinder-project/issues/19) |
| `pipeline/` : orchestration, chaîne de bout en bout (phase 7) | Guillaume | Alan | non commencé | [#20](https://github.com/alanmary1789-svg/soundfinder-project/issues/20) |
| `ui/` : interface et préécoute | Guillaume | Alan | non commencé | [#21](https://github.com/alanmary1789-svg/soundfinder-project/issues/21) |
| Intégration continue (pytest + Ruff) | à désigner | — | non prioritaire | [#22](https://github.com/alanmary1789-svg/soundfinder-project/issues/22) |

## Contrats des modules

Chaque responsable décrit dans `docs/` ce que son module reçoit, renvoie et lève comme
erreurs.

| Contrat | État |
|---|---|
| `docs/separation_contract.md` | écrit (Alan) |
| `docs/storage_contract.md` | écrit (Guillaume) |
| `docs/indexing_contract.md` | écrit (Guillaume) |
| `docs/audio_contract.md` | à écrire (Charles pour les samples, Alan pour le morceau de référence) |
| `docs/segmentation_contract.md` | à écrire (Charles) |
| `docs/classification_contract.md` | à écrire (Charles, puis M3) |
| `docs/features_contract.md`, `docs/similarity_contract.md` | à écrire (Alan et Charles) |

## Règles communes

1. **Un responsable par module.** Il décide de l'API, des choix techniques et des
   réglages de son module.
2. **On ne modifie le module d'un autre que par une Pull Request qu'il relit.** Les
   mesures et les propositions sont les bienvenues ; la décision revient au responsable.
3. **Chaque responsable écrit le contrat de son module** dans `docs/` et prévient
   l'équipe avant tout changement incompatible.
4. **Une Issue GitHub par livrable**, avec son responsable, son objectif, ses entrées et
   sorties et ses critères d'acceptation. Elle est assignée à son responsable une fois
   la répartition validée.
5. **Une branche par fonctionnalité**, fusionnée dans `main` uniquement par une Pull
   Request approuvée par un autre membre, après `python -m pytest` et `ruff check .`.
6. **Fusion par « Create a merge commit »**, jamais par « Squash and merge » : plusieurs
   branches contiennent les commits d'autres branches.

## Mise à jour de ce document

Toute modification de la répartition passe par une Pull Request sur ce fichier,
relue par les membres concernés.
