# Répartition des rôles — SoundFinder V1

Ce document fixe qui est responsable de chaque module et de chaque livrable de la V1.
Il complète la fiche d'organisation V1 et la remplace sur les points où les rôles ont
été échangés. Répartition validée par Alan et Charles le 7 décembre 2026 ; les autres
membres la valident en relisant la Pull Request qui ajoute ce fichier.

## Membres

| Membre | Compte GitHub | Rôle principal |
|---|---|---|
| Alan Mary | `alanmary1789-svg` | M2 : séparation de sources ; décodage du morceau de référence |
| Charles Bouzou | `ChaBou13` | M1 : décodage des samples ; segmentation et classification des coups de batterie |
| Guillaume Surleau | `gui2L` | M5 : stockage, indexation, orchestration et interface |
| Hugo | à compléter | M3 ou M4 : à désigner |
| Exodus Soenen | à compléter | M3 ou M4 : à désigner |

- **M3** : classification apprise et protocole ML (dataset, baseline, matrice de confusion).
- **M4** : features, embeddings et recherche par similarité (Top-K, Precision@5, nDCG@5).

## Écarts avec la fiche d'organisation V1

- **Segmentation** : prévue pour M2 (Alan), elle est prise en charge par Charles, qui
  l'a développée avec la classification des coups de batterie (PR n° 7).
- **Décodage du morceau de référence** : prévu pour M1 (Charles), il est pris en charge
  par Alan, qui en a écrit la version provisoire (`load_track`) pour la séparation.
  Le décodeur des samples reste à Charles jusqu'à sa fusion, puis le module `audio/`
  passe à Alan.
- Les autres rôles sont inchangés.

## Responsabilités par module et par livrable

| Module / livrable | Responsable | Appui | État au 7 décembre | Prochaine étape |
|---|---|---|---|---|
| `audio/` : décodeur des samples | Charles | Alan (relecture) | prêt, non fusionné (`feature/audio`) | Pull Request, puis le module passe à Alan |
| `audio/` : morceau de référence | Alan | Guillaume (format `AudioData` de l'indexeur) | `load_track` provisoire dans `separation/io.py` | lecture stéréo de durée libre, puis suppression de `load_track` |
| `separation/` : HPSS, Demucs, évaluation | Alan | — | fusionné et évalué (PR n° 2 et 3) | temps sur un PC Windows sans carte NVIDIA, morceau complet |
| `segmentation/` : onsets, découpage, soustraction de la hi-hat | Charles | Alan (mesures) | fusionné (PR n° 7), rangé dans `separation/` | déplacer dans `segmentation/`, écrire le contrat, ne plus s'arrêter sans hi-hat isolée |
| `classification/` : règles de batterie | Charles | Alan (mesures) | fusionné (PR n° 7) | régler les seuils sur des batteries séparées par Demucs |
| Classifieur appris (phase 6) | M3 | Charles | non commencé | dataset, baseline, matrice de confusion |
| `features/`, `similarity/` : descripteurs et Top-K | M4 | M3 | non commencé | descripteurs DSP, similarité cosinus, Top-K |
| `storage/`, `indexing/` | Guillaume | Alan (décodeur) | fusionné (PR n° 4, 5 et 6) | brancher le vrai décodeur et le vrai encodeur |
| `pipeline/` : orchestration, chaîne de bout en bout (phase 7) | Guillaume | Alan | non commencé | morceau → one-shots → Top-K |
| `ui/` : interface et préécoute | Guillaume | Alan | non commencé | après le pipeline |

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
| `docs/features_contract.md`, `docs/similarity_contract.md` | à écrire (M4) |

## Règles communes

1. **Un responsable par module.** Il décide de l'API, des choix techniques et des
   réglages de son module.
2. **On ne modifie le module d'un autre que par une Pull Request qu'il relit.** Les
   mesures et les propositions sont les bienvenues ; la décision revient au responsable.
3. **Chaque responsable écrit le contrat de son module** dans `docs/` et prévient
   l'équipe avant tout changement incompatible.
4. **Une Issue GitHub par livrable**, avec son responsable, son objectif, ses entrées et
   sorties et ses critères d'acceptation.
5. **Une branche par fonctionnalité**, fusionnée dans `main` uniquement par une Pull
   Request approuvée par un autre membre, après `python -m pytest` et `ruff check .`.
6. **Fusion par « Create a merge commit »**, jamais par « Squash and merge » : plusieurs
   branches contiennent les commits d'autres branches.

## Mise à jour de ce document

Toute modification de la répartition passe par une Pull Request sur ce fichier,
relue par les membres concernés.
