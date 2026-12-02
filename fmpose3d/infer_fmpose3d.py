"""
inférence 2D (SuperAnimal via DeepLabCut) puis 3D (FMPose3D) sur des images, guidée par le readme du repo FMPose3D partie, partie sur les animaux.

Le dossier d'entrée peut contenir :
  - directement des images et sera traité comme une seule séquence ;
  - des sous-dossiers d'images qui seront chacun traité comme une séquence.

pour chaque séquence, le script enregistre dans <out>/<séquence>/ :
  - poses.npz : keypoints_2d (F, 26, 2), scores_2d (F, 26), poses_3d (F, 26, 3),
                poses_3d_world (F, 26, 3), valid (F,), frames (F,), image_size (2,)
  - pose2D/   : chaque image avec les keypoints 2D dessinés
  - pose3D/   : une figure 3D par image

installation :
    pip install "fmpose3d[animals]" opencv-python matplotlib numpy

commande pour lancer :
    python infer_fmpose3d.py --input frames --out predictions

Note: ici l'inférence en 2 parties (2D puis 3D) passe directement par l'API prévue pour, qui se charge de :
- télécharger les poids des modèles,
- faire l'inférence de la détection de l'animal sur l'image via un détecteur faster R-CNN
- faire l'inférence 2D avec SuperAnimal via DeepLabCut
- préparer l'entrée du lifter en mettant en forme les keypoints 2D et en les normalisant par rapport à la taille de l'image,
- faire l'inférence 3D avec FMPose3D (tire plusieurs bruits de départ, intègre l'ODE du flow matching en quelques pas, puis fusionne les hypothèses avec RPEA),
- post traite le résultat : pour les animaux elle applique une limb regularization (sur la longueur des membres).

Par exemple : toute la partie détection/isolation de l'animal est déjà faite chez nous pour nos images, donc typiquement on peut s'en passer.

Pour pouvoir voir ce qui est fait à chaque étape et pourquoi pas le reproduire nous même en vue de mieux le controler (si on change de modèle 2D par exemple), on pourra aller
voir le code de l'API depuis leur repo : fmpose3d/inference_api/.

En gros, elle se charge toute seule de la partie 'échafaudage' pour les modèles 2D et 3D qu'elle connait et qu'elle utilise.

Une fois les frames dans des sous-dossiers, pour lancer l'inférence sur chaque sous dossier : python infer_fmpose3d.py --input frames --out predictions --skeleton animal3d_skeleton.json

Sur le squelette 2D : point vert = confiance ≥ 0,3 donc point probablement bien placé / point rouge = confiance < 0,3, modèle bcp moins sur de lui (occultation ?)


"""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}


# ---------------------------------------------------------------------------
# Lecture des séquences (navigation dans l'arborescence)
# ---------------------------------------------------------------------------


def list_images(folder: Path) -> list[Path]:
    return sorted(p for p in folder.iterdir() if p.suffix.lower() in IMG_EXTS)


def find_sequences(root: Path) -> dict[str, list[Path]]:
    """Retourne {nom_de_séquence: [chemins d'images triés]}."""
    if root.is_file():
        return {root.stem: [root]}
    direct = list_images(root)
    if direct:
        return {root.name: direct}
    seqs = {}
    for sub in sorted(p for p in root.iterdir() if p.is_dir()):
        imgs = list_images(sub)
        if imgs:
            seqs[sub.name] = imgs
    return seqs


# ---------------------------------------------------------------------------
# Visualisation
# ---------------------------------------------------------------------------


def load_edges(path: str | None) -> list[tuple[int, int]]:
    """Liste d'arêtes du squelette, depuis un JSON [[i, j], ...]. Vide si absent."""
    if not path:
        return []
    with open(path, encoding="utf-8") as f:
        return [tuple(e) for e in json.load(f)]


def draw_2d(
    img_path: Path,
    kpts: np.ndarray,
    scores: np.ndarray,
    edges,
    out_path: Path,
    min_score: float,
):
    img = cv2.imread(str(img_path))
    for i, j in edges:
        if scores[i] >= min_score and scores[j] >= min_score:
            p1 = tuple(int(v) for v in kpts[i])
            p2 = tuple(int(v) for v in kpts[j])
            cv2.line(img, p1, p2, (255, 200, 0), 1, cv2.LINE_AA)
    for k, (x, y) in enumerate(kpts):
        if np.isnan(x) or np.isnan(y):
            continue
        color = (0, 200, 0) if scores[k] >= min_score else (0, 0, 255)
        cv2.circle(img, (int(x), int(y)), 2, color, -1, cv2.LINE_AA)
        cv2.putText(
            img,
            str(k),
            (int(x) + 2, int(y) - 2),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.25,
            color,
            1,
            cv2.LINE_AA,
        )
    cv2.imwrite(str(out_path), img)


def draw_3d(pose: np.ndarray, edges, out_path: Path, title: str):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig = plt.figure(figsize=(5, 5))
    ax = fig.add_subplot(111, projection="3d")
    x, y, z = pose[:, 0], pose[:, 1], pose[:, 2]
    ax.scatter(x, y, z, s=12, c="tab:blue")
    for i, j in edges:
        ax.plot([x[i], x[j]], [y[i], y[j]], [z[i], z[j]], c="tab:orange", lw=1.5)
    for k in range(len(pose)):
        ax.text(x[k], y[k], z[k], str(k), fontsize=6)
    # Axes à la même échelle pour ne pas déformer le squelette
    centre = pose.mean(axis=0)
    r = np.nanmax(np.abs(pose - centre)) or 1.0
    ax.set_xlim(centre[0] - r, centre[0] + r)
    ax.set_ylim(centre[1] - r, centre[1] + r)
    ax.set_zlim(centre[2] - r, centre[2] + r)
    ax.set_title(title, fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Inférence
# ---------------------------------------------------------------------------


def run_sequence(
    api,
    name: str,
    images: list[Path],
    out_root: Path,
    seed: int,
    vis: bool,
    edges,
    min_score: float,
):
    out_dir = out_root / name
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"\n=== {name} : {len(images)} image(s)")

    # 1) 2D : SuperAnimal, sortie au format prévu pour Animal3D (26 articulations)
    r2d = api.prepare_2d([str(p) for p in images])
    print(f"  2D : statut = {r2d.status} ({r2d.status_message})")
    kpts_2d = np.asarray(r2d.keypoints)[0]  # (F, 26, 2), 1er individu
    scores = np.asarray(r2d.scores)[0]  # (F, 26)

    # 2) 3D : lifting FMPose3D à partir des keypoints 2D
    r3d = api.pose_3d(r2d.keypoints, r2d.image_size, seed=seed)
    print(f"  3D : statut = {r3d.status} ({r3d.status_message})")
    poses_3d = np.asarray(r3d.poses_3d)  # (F, 26, 3) relatif à la racine
    poses_3d_world = np.asarray(r3d.poses_3d_world)  # (F, 26, 3) membres régularisés

    valid = r3d.valid_frames_mask
    if valid is None:
        valid = np.ones(len(images), dtype=bool)
    valid = np.asarray(valid, dtype=bool)

    np.savez(
        out_dir / "poses.npz",
        keypoints_2d=kpts_2d,
        scores_2d=scores,
        poses_3d=poses_3d,
        poses_3d_world=poses_3d_world,
        valid=valid,
        frames=np.array([p.name for p in images]),
        image_size=np.array(r2d.image_size),
    )
    print(f"  -> {out_dir / 'poses.npz'}  ({valid.sum()}/{len(valid)} images valides)")

    if not vis:
        return
    (out_dir / "pose2D").mkdir(exist_ok=True)
    (out_dir / "pose3D").mkdir(exist_ok=True)
    for f, img_path in enumerate(images):
        draw_2d(
            img_path,
            kpts_2d[f],
            scores[f],
            edges,
            out_dir / "pose2D" / f"{img_path.stem}_2d.png",
            min_score,
        )
        if valid[f]:
            draw_3d(
                poses_3d_world[f],
                edges,
                out_dir / "pose3D" / f"{img_path.stem}_3d.png",
                f"{name} - {img_path.stem}",
            )
    print(f"  -> visualisations dans {out_dir}")


def main():
    parser = argparse.ArgumentParser(
        description="Inférence 2D + 3D avec FMPose3D (animaux)."
    )
    parser.add_argument(
        "--input",
        required=True,
        help="Image, dossier d'images, ou dossier de sous-dossiers (un par vidéo)",
    )
    parser.add_argument("--out", default="predictions", help="Dossier de sortie")
    parser.add_argument(
        "--device", default=None, help="'cuda:0' ou 'cpu' (auto par défaut)"
    )
    parser.add_argument(
        "--seed", type=int, default=42, help="Graine pour un résultat reproductible"
    )
    parser.add_argument(
        "--weights",
        default=None,
        help="Chemin vers un .pth local (sinon téléchargé depuis Hugging Face)",
    )
    parser.add_argument(
        "--skeleton",
        default=None,
        help="JSON [[i, j], ...] des arêtes du squelette à dessiner (optionnel)",
    )
    parser.add_argument(
        "--min-score",
        type=float,
        default=0.3,
        help="Seuil de confiance 2D pour l'affichage (vert / rouge)",
    )
    parser.add_argument(
        "--no-vis", action="store_true", help="Ne pas générer les images"
    )
    args = parser.parse_args()

    from fmpose3d import FMPose3DInference

    seqs = find_sequences(Path(args.input))
    if not seqs:
        raise SystemExit(f"Aucune image trouvée dans {args.input}")
    print(f"{len(seqs)} séquence(s) trouvée(s)")

    api = FMPose3DInference.for_animals(
        model_weights_path=args.weights, device=args.device
    )
    edges = load_edges(args.skeleton)
    out_root = Path(args.out)

    for name, images in seqs.items():
        try:
            run_sequence(
                api,
                name,
                images,
                out_root,
                args.seed,
                not args.no_vis,
                edges,
                args.min_score,
            )
        except ValueError as e:
            # L'API lève ValueError si aucune pose 2D n'est trouvée
            print(f"  [!] {name} ignorée : {e}")


if __name__ == "__main__":
    main()
