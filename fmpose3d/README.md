# Concernant "l'échafaudage" pour la partie FMPose3D (passage d'un squelette 2D à un squelette 3D). Tout cela est retrouvable et tiré de leur github.

### Entrée attendue
- des keypoints 2D sous forme d'un tableau (nb_images, 26, 2) avec 26 = nombre d'articulations et les coordonnées en pixels.
- ordre imposé pour les keypoints : celui d'Animal3D, c'est-à-dire: points 0–1 yeux, 3–6 sabots, 7 base de la queue, 18 cou (articulation racine), 24 nez, etc. Le graphe du GCN repose sur cet ordre. Quel que soit le modèle 2D choisi, il faudra convertir sa sortie vers ces 26 points, dans cet ordre.
- taille de l'image à renseigner, pour normaliser les pixels. Elle doit être celle de l'image dans laquelle les keypoints 2D sont. Pour nous ça devrait être du 224*224 comme les images d'origine, mais attention si un modèle 2D les redimensionne. 
- un seul individu par image, ça c'est déjà ok pour nous.

### Ce que FMPose3D ne gère pas et qu'il faut vérifer avant l'inférence
- toujours fournir 26 points au modèle (il ne peut pas manquer de points dans le squelette 2D). Attention si des points ont été placés par la 2D au pif avec peu de confiance ! ==> stratégie sur la 2D d'interpolation, ou de suppression et remplacement de points pour lesquels le modèle est trop peu confiant ?
- une image sans squelette 2D pourrait quand même passer dans le modèle (c'est le cas avec l'API), donc à faire attention.

### Fonctionnement du modèle
- image par image (pas d'info temporelle, chaque image est indépendante des autres). A nous de possiblement ajouter du lissage (un même points peut pas être trop éloigné du même entre deux frames qui se suivent par exemple).
- le papier part de plusieurs bruits 3D (plusieurs hypothèses) puis les fusionne articulation par articulation en pondérant chacune selon sa reprojection en 2D. L'API, elle, ne fait qu'un tirage ==> partie à ajouter nous-mêmes. Car c'est un gain de performance probable et une manière de quantifier l'incertitude (plusieurs poses 3D pour la même image et on choisit la meilleure en reprojetant en 2D). 
- de la même façon, pour les humains le modèle (l'API utilisée ici) traite aussi une version miroir de la pose 2D mais pas pour les animaux.
- fixer une seed est indispensable pour avoir des résultats reproductibles comme on part d'un bruit 3D aléatoire.
- gérer le fait que les séquences soient pas toutes au même fps (2 à 3), donc ça donne pas toujours le même nombre de frame (surtout pour la partie classif d'après je pense) et pour un même nombre d'image on a pas la même durée de représentée.

### Sorties du modèle
- une sortie brute (nb_images, 26, 3) et une sortie avec membres régularisés qui place les animaux 'debout', spécifique au fonctionnement de l'API. Attention pour nous pour ça pour des vaches couchées par exemple.
- unités arbitraires : la distance cou–base de la queue tourne autour de 0,74 en médiane quelle que soit la vache, mais varie de 0,3 à 1,5 d'une image à l'autre (erreurs de reconstruction).
- l'API utilisée ne fournit qu'une pose par image comme déjà signalé.

### Ce qui est important pour nous 
- tout ce qui concerne les entrées et les façons d'améliorer l'inférence.
- l'incertitude avec les plusieurs bruits aléatoires de départ vont permettre d'évaluer de manière "interne" les performances du modèle, sans avoir de vérité terrain. On pourra aussi se servir de la cohérence des squelettes et articulations 3D entre chaque frame d'une même vidéo. Ces différentes poses 3D générés pourront aussi servir à la prédiction finale en suivant leur méthodologie dans leur papier (reprojeter la 3D en 2D au fur et à mesure), en étudiant comment faire cette reprojection sans paramètres de caméra.
- attention aux images qui ne passent pas bien la 2D.
- on peut stocker toutes les infos dans des .npz (2D, scores, 3D, fiabilité, fps, taille de l'image, etc...)