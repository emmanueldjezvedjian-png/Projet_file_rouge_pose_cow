"""
script pour extraire les frames de vidéos mp4.

pour chaque vidéo du dossier d'entrée, crée un sous-dossier du même nom dans le dossier de sortie, contenant les images frame_00000.jpg, frame_00001.jpg, ...

a lancer avec :
    python extract_frames.py --videos sample --out frames
"""

import argparse
from pathlib import Path

import cv2

VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv", ".m4v"}


def list_videos(path: Path) -> list[Path]:
    if path.is_file():
        return [path]
    return sorted(p for p in path.iterdir() if p.suffix.lower() in VIDEO_EXTS)


def extract(video: Path, out_root: Path, target_fps: float | None) -> int:
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        print(f"  [!] Impossible d'ouvrir {video.name}")
        return 0

    src_fps = cap.get(cv2.CAP_PROP_FPS) or 0
    n_total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    # Garder une image sur `step` si on demande un fps plus faible que la source
    step = 1
    if target_fps and src_fps > 0 and target_fps < src_fps:
        step = max(1, round(src_fps / target_fps))

    out_dir = out_root / video.stem
    out_dir.mkdir(parents=True, exist_ok=True)

    idx, saved = 0, 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if idx % step == 0:
            cv2.imwrite(str(out_dir / f"frame_{saved:05d}.jpg"), frame)
            saved += 1
        idx += 1
    cap.release()

    print(
        f"  {video.name}: {saved} images gardées sur {n_total} "
        f"(source {src_fps:.1f} fps, 1 sur {step}) -> {out_dir}"
    )
    return saved


def main():
    parser = argparse.ArgumentParser(description="Extraire les frames de vidéos.")
    parser.add_argument(
        "--videos", required=True, help="Une vidéo ou un dossier de vidéos"
    )
    parser.add_argument(
        "--out", default="frames", help="Dossier de sortie (défaut : frames)"
    )
    parser.add_argument(
        "--fps",
        type=float,
        default=None,
        help="Fréquence cible ; par défaut toutes les images sont gardées",
    )
    args = parser.parse_args()

    videos = list_videos(Path(args.videos))
    if not videos:
        raise SystemExit(f"Aucune vidéo trouvée dans {args.videos}")

    out_root = Path(args.out)
    print(f"{len(videos)} vidéo(s) à traiter")
    for v in videos:
        extract(v, out_root, args.fps)


if __name__ == "__main__":
    main()
