"""Aplicacion de reconocimiento facial en vivo (cuatro etapas por cuadro).

1. Captura        -> cv2.VideoCapture
2. Deteccion      -> detector.DetectorRostros + recortar_rostro
3. Reconocimiento -> reconocedor.Reconocedor (fine-tuning), con umbral de 'Desconocido'
4. Visualizacion  -> cajas, nombre, confianza y FPS

Uso:  python src/app.py --modelo models/modelo_rostros.pt --camara 0
Salir con la tecla 'q'.
"""
import argparse
import time
from collections import deque

import cv2
import numpy as np

import config
from detector import DetectorRostros, recortar_rostro
from reconocedor import DESCONOCIDO, Reconocedor


class Pista:
    """Un rostro seguido entre cuadros: guarda las ultimas probabilidades para suavizar."""

    def __init__(self, caja, ventana):
        self.caja = caja
        self.historial = deque(maxlen=ventana)
        self.etiqueta, self.confianza = DESCONOCIDO, 0.0
        self.sin_ver = 0


def iou(a, b):
    ax1, ay1, ax2, ay2 = a[0], a[1], a[0] + a[2], a[1] + a[3]
    bx1, by1, bx2, by2 = b[0], b[1], b[0] + b[2], b[1] + b[3]
    iw, ih = max(0, min(ax2, bx2) - max(ax1, bx1)), max(0, min(ay2, by2) - max(ay1, by1))
    inter = iw * ih
    union = a[2] * a[3] + b[2] * b[3] - inter
    return inter / union if union > 0 else 0.0


def asociar(pistas, cajas, ventana, iou_min=0.3):
    """Empareja cada caja detectada con la pista de mayor IoU; crea pistas nuevas si no hay."""
    usadas, resultado = set(), []
    for caja in cajas:
        mejor, mejor_iou = None, iou_min
        for i, p in enumerate(pistas):
            if i in usadas:
                continue
            v = iou(caja, p.caja)
            if v > mejor_iou:
                mejor, mejor_iou = i, v
        if mejor is None:
            pistas.append(Pista(caja, ventana))
            mejor = len(pistas) - 1
        usadas.add(mejor)
        pistas[mejor].caja, pistas[mejor].sin_ver = caja, 0
        resultado.append(pistas[mejor])
    for i, p in enumerate(pistas):
        if i not in usadas:
            p.sin_ver += 1
    pistas[:] = [p for p in pistas if p.sin_ver <= 5]
    return resultado


def dibujar(frame, pista, fps_texto=None):
    x, y, w, h = pista.caja[:4]
    conocido = pista.etiqueta != DESCONOCIDO
    color = (0, 200, 0) if conocido else (0, 0, 220)
    cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
    texto = f"{pista.etiqueta} {pista.confianza * 100:.0f}%"
    (tw, th), _ = cv2.getTextSize(texto, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
    cv2.rectangle(frame, (x, max(0, y - th - 10)), (x + tw + 6, max(th + 10, y)), color, -1)
    cv2.putText(frame, texto, (x + 3, max(th + 3, y - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)


def parsear():
    p = argparse.ArgumentParser(description="Reconocimiento facial en vivo")
    p.add_argument("--modelo", default=str(config.MODELO_RUTA), help="ruta al .pt exportado")
    p.add_argument("--camara", type=int, default=config.CAMARA_INDICE, help="indice de la camara")
    p.add_argument("--umbral", type=float, default=config.UMBRAL_RECONOCIMIENTO,
                   help="umbral de confianza para 'Desconocido' (por defecto el del modelo)")
    p.add_argument("--umbral-deteccion", type=float, default=config.UMBRAL_DETECCION)
    p.add_argument("--margen", type=float, default=config.MARGEN_RECORTE)
    p.add_argument("--cada", type=int, default=config.RECONOCER_CADA,
                   help="reconocer cada N cuadros (1 = todos)")
    p.add_argument("--ventana", type=int, default=config.VENTANA_SUAVIZADO)
    p.add_argument("--ancho", type=int, default=config.ANCHO_CAMARA)
    p.add_argument("--alto", type=int, default=config.ALTO_CAMARA)
    return p.parse_args()


def main():
    a = parsear()
    reconocedor = Reconocedor(a.modelo, a.umbral)
    detector = DetectorRostros(a.umbral_deteccion)
    cam = cv2.VideoCapture(a.camara)
    cam.set(cv2.CAP_PROP_FRAME_WIDTH, a.ancho)
    cam.set(cv2.CAP_PROP_FRAME_HEIGHT, a.alto)
    if not cam.isOpened():
        raise SystemExit(f"No se pudo abrir la camara {a.camara}")
    print(f"Clases: {reconocedor.clases} | umbral: {reconocedor.umbral:.2f} | "
          f"dispositivo: {reconocedor.dispositivo}")

    pistas, n, fps, t_prev = [], 0, 0.0, time.perf_counter()
    while True:
        ok, frame = cam.read()                                   # 1. captura
        if not ok:
            break
        cajas = detector.detectar(frame)                         # 2. deteccion
        activas = asociar(pistas, cajas, a.ventana)

        if n % a.cada == 0 and activas:                          # 3. reconocimiento
            recortes = [recortar_rostro(frame, p.caja, a.margen) for p in activas]
            for p, probs in zip(activas, reconocedor.probabilidades(recortes)):
                p.historial.append(probs)
        for p in activas:
            if p.historial:                                      # promedio de los ultimos cuadros
                p.etiqueta, p.confianza = reconocedor.decidir(np.mean(p.historial, axis=0))
            dibujar(frame, p)                                    # 4. visualizacion

        ahora = time.perf_counter()
        fps = 0.9 * fps + 0.1 / max(ahora - t_prev, 1e-6) if fps else 1 / max(ahora - t_prev, 1e-6)
        t_prev = ahora
        cv2.putText(frame, f"FPS: {fps:.1f}", (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
        cv2.imshow("Reconocimiento facial (q para salir)", frame)
        n += 1
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
    cam.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
