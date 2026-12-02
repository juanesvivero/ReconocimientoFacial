"""Extrae recortes de rostro desde un video (o la camara) para armar el dataset.

Cada grabacion es una SESION; el notebook divide train/val/test por sesion, no por imagen.

Ejemplos:
  python scripts/capturar_rostros.py --video juan_dia1.mp4 --persona juan --sesion dia1
  python scripts/capturar_rostros.py --camara 0 --persona ana --sesion dia2 --segundos 45
  python scripts/capturar_rostros.py --fotos mis_fotos/ --persona juan --sesion fotos
  python scripts/capturar_rostros.py --video x.mp4 --persona desconocidos --sesion s1   # no registrados

Salida: data/raw/<persona>/<sesion>/<persona>_<sesion>_00001.jpg
"""
import argparse
import sys
import time
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from config import MARGEN_RECORTE, RAIZ  # noqa: E402
from detector import DetectorRostros, recortar_rostro  # noqa: E402


def guardar(frame, caja, ruta, margen):
    recorte = recortar_rostro(frame, caja, margen)
    if recorte.shape[0] > 448:   # el modelo usa 224 px; no hace falta guardar mas
        recorte = cv2.resize(recorte, (448, 448), interpolation=cv2.INTER_AREA)
    cv2.imwrite(str(ruta), recorte)


def procesar_fotos(carpeta, destino, a):
    """Fotos del titular: puede haber gente al fondo, asi que se toma el rostro mas grande."""
    detector, guardadas = DetectorRostros(), 0
    for f in sorted(carpeta.iterdir()):
        if f.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
            continue
        img = cv2.imread(str(f))
        cajas = detector.detectar(img) if img is not None else []
        if not cajas:
            print(f"Sin rostro: {f.name}")
            continue
        guardadas += 1
        guardar(img, max(cajas, key=lambda c: c[2] * c[3]),
                destino / f"{a.persona}_{a.sesion}_{guardadas:05d}.jpg", a.margen)
    print(f"{guardadas} rostros guardados en {destino}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    fuente = p.add_mutually_exclusive_group(required=True)
    fuente.add_argument("--video", help="archivo de video")
    fuente.add_argument("--camara", type=int, help="indice de camara (graba en vivo)")
    fuente.add_argument("--fotos", help="carpeta con fotos sueltas (se guarda el rostro mas grande de cada una)")
    p.add_argument("--persona", required=True, help="nombre de la carpeta/clase")
    p.add_argument("--sesion", required=True, help="identificador de la grabacion (p. ej. dia1_luz)")
    p.add_argument("--salida", default=str(RAIZ / "data" / "raw"))
    p.add_argument("--cada", type=int, default=5, help="guarda 1 de cada N cuadros (evita casi-duplicados)")
    p.add_argument("--segundos", type=float, default=60, help="limite de duracion en modo camara")
    p.add_argument("--margen", type=float, default=MARGEN_RECORTE)
    p.add_argument("--min-lado", type=int, default=60, help="descarta rostros menores a N px")
    a = p.parse_args()

    destino = Path(a.salida) / a.persona / a.sesion
    destino.mkdir(parents=True, exist_ok=True)
    if a.fotos:
        procesar_fotos(Path(a.fotos), destino, a)
        return
    cap = cv2.VideoCapture(a.video if a.video else a.camara)
    if not cap.isOpened():
        raise SystemExit("No se pudo abrir la fuente de video")
    detector = DetectorRostros()

    guardadas, n, t0 = 0, 0, time.time()
    while True:
        ok, frame = cap.read()
        if not ok or (a.camara is not None and time.time() - t0 > a.segundos):
            break
        n += 1
        if n % a.cada == 0:
            cajas = detector.detectar(frame)
            # Solo cuadros con exactamente un rostro, para no mezclar personas en la carpeta.
            if len(cajas) == 1 and min(cajas[0][2:4]) >= a.min_lado:
                guardadas += 1
                guardar(frame, cajas[0], destino / f"{a.persona}_{a.sesion}_{guardadas:05d}.jpg", a.margen)
        if a.camara is not None:
            cv2.putText(frame, f"{a.persona}/{a.sesion}: {guardadas} rostros (q para terminar)",
                        (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
            cv2.imshow("Captura", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    cap.release()
    cv2.destroyAllWindows()
    print(f"{guardadas} rostros guardados en {destino}")
    if guardadas < 80:
        print("Aviso: se piden >= 80 rostros por persona en total; sigue grabando mas sesiones.")


if __name__ == "__main__":
    main()
