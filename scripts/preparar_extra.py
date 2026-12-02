"""Convierte el dataset extra del profesor (carpetas por personaje, fotos de tamaños variados)
en recortes de rostro con el MISMO detector y recorte que usa la aplicacion.

  python scripts/preparar_extra.py --entrada "../dataset" --salida data/extra

Por imagen: detecta rostros y guarda el mas grande. Si no detecta nada y la imagen es
pequena (<= 400 px de lado mayor), se asume que ya es un recorte de rostro y se conserva.
"""
import argparse
import sys
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from config import MARGEN_RECORTE, RAIZ  # noqa: E402
from detector import DetectorRostros, recortar_rostro  # noqa: E402

EXT = {".jpg", ".jpeg", ".png"}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--entrada", required=True, help="carpeta con una subcarpeta por personaje")
    p.add_argument("--salida", default=str(RAIZ / "data" / "extra"))
    p.add_argument("--margen", type=float, default=MARGEN_RECORTE)
    a = p.parse_args()

    detector = DetectorRostros(umbral=0.5)
    for carpeta in sorted(d for d in Path(a.entrada).iterdir() if d.is_dir()):
        destino = Path(a.salida) / carpeta.name
        destino.mkdir(parents=True, exist_ok=True)
        ok = sin_rostro = 0
        for f in sorted(carpeta.iterdir()):
            if f.suffix.lower() not in EXT:
                continue
            img = cv2.imread(str(f))
            if img is None:
                continue
            cajas = detector.detectar(img)
            if cajas:
                mayor = max(cajas, key=lambda c: c[2] * c[3])
                recorte = recortar_rostro(img, mayor, a.margen)
            elif max(img.shape[:2]) <= 400:
                recorte = img                      # ya es un recorte
            else:
                sin_rostro += 1
                continue
            cv2.imwrite(str(destino / f"{f.stem}.jpg"), recorte)
            ok += 1
        print(f"{carpeta.name}: {ok} recortes, {sin_rostro} imagenes sin rostro descartadas")


if __name__ == "__main__":
    main()
