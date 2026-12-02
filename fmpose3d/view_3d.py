"""
petite vue 3D interactive du squelette 3D d'une frame.

pour ouvrir la fenêtre de la frame de son choix :
    python view_3d.py --npz predictions/<video>/poses.npz --frame 10

et pour voir sans la normalisation incluse dans le pipeline :
    python view_3d.py --npz predictions/<video>/poses.npz --frame 10 --key poses_3d
"""

import argparse
import json

import matplotlib.pyplot as plt
import numpy as np


def main():
    parser = argparse.ArgumentParser(
        description="Afficher une pose 3D en vue interactive."
    )
    parser.add_argument(
        "--npz", required=True, help="Fichier poses.npz produit par infer_fmpose3d.py"
    )
    parser.add_argument(
        "--frame", type=int, required=True, help="Index de la frame (0 = première)"
    )
    parser.add_argument(
        "--key",
        default="poses_3d_world",
        help="poses_3d_world (membres régularisés, défaut) ou poses_3d (brut)",
    )
    parser.add_argument(
        "--skeleton",
        default="animal3d_skeleton.json",
        help="JSON des arêtes [[i, j], ...]",
    )
    args = parser.parse_args()

    data = np.load(args.npz)
    pose = data[args.key][args.frame]  # (26, 3)
    edges = json.load(open(args.skeleton, encoding="utf-8"))
    frame_name = str(data["frames"][args.frame])

    fig = plt.figure(figsize=(7, 7))
    ax = fig.add_subplot(111, projection="3d")
    x, y, z = pose[:, 0], pose[:, 1], pose[:, 2]

    ax.scatter(x, y, z, s=25, c="tab:blue")
    for i, j in edges:
        ax.plot([x[i], x[j]], [y[i], y[j]], [z[i], z[j]], c="tab:orange", lw=2)
    for k in range(len(pose)):
        ax.text(x[k], y[k], z[k], str(k), fontsize=8)

    # Même échelle sur les trois axes pour ne pas déformer le squelette
    centre = pose.mean(axis=0)
    r = np.abs(pose - centre).max()
    ax.set_xlim(centre[0] - r, centre[0] + r)
    ax.set_ylim(centre[1] - r, centre[1] + r)
    ax.set_zlim(centre[2] - r, centre[2] + r)
    ax.set_box_aspect((1, 1, 1))
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_zlabel("z")
    ax.set_title(f"{frame_name} ({args.key})")

    plt.show()  # fenêtre interactive : clic gauche = rotation, molette / clic droit = zoom


if __name__ == "__main__":
    main()
