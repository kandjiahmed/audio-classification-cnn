# Classification de sons environnementaux par deep learning (MLP vs CNN)

Projet du cours *Apprentissage automatique*, Master 1 (Université Paul Sabatier, Toulouse), mai 2024.

**Objectif :** reconnaître automatiquement le type d'un son parmi 10 catégories (tronçonneuse, tic-tac d'horloge, feu qui crépite, pleurs de bébé, chien, pluie…) et comparer deux architectures de réseaux de neurones : un perceptron multicouche (MLP) et un réseau convolutif (CNN).

## Données

Jeu de données **ESC-10** (Environmental Sound Classification) : 400 enregistrements audio, 320 pour l'apprentissage et 80 pour le test. Chaque son est converti en **spectrogramme** (image 128 × 216) avec librosa, puis traité comme une image par les réseaux.

![Exemples de spectrogrammes](figures/spectrogrammes.png)

## Démarche

1. Chargement des sons et calcul des spectrogrammes.
2. Modèles de base : MLP à une couche cachée, CNN à trois couches de convolution.
3. Amélioration des architectures : couches supplémentaires, normalisation des activations (batch normalization).
4. Comparaison des optimiseurs Adam et SGD.

## Résultats (précision sur le jeu de test)

| Modèle | Optimiseur | Précision test |
|---|---|---|
| MLP de base | Adam | 26,3 % |
| CNN de base | Adam | 57,5 % |
| MLP amélioré | SGD | 63,8 % |
| MLP amélioré | Adam | 68,8 % |
| CNN amélioré | SGD | 75,0 % |
| **CNN amélioré** | **Adam** | **80,0 %** |

![Courbe d'apprentissage du CNN amélioré](figures/cnn_accuracy.png)

**Conclusion :** le CNN exploite la structure temps-fréquence des spectrogrammes et dépasse nettement le MLP. L'écart entre précision d'apprentissage (99 %) et de test (80 %) montre un surapprentissage, attendu avec seulement 320 exemples : l'augmentation de données serait la prochaine étape.

Analyse détaillée : voir le [rapport](docs/rapport.pdf).

## Lancer le projet

```bash
pip install -r requirements.txt
jupyter notebook audio_classification_esc10.ipynb
```

Le notebook télécharge le jeu de données au début de l'exécution. Il est conçu pour Google Colab (GPU recommandé).

## Technologies

Python · PyTorch · librosa · NumPy · matplotlib

## Auteurs

Ahmed Kandji, Oumou Hawa Bah
