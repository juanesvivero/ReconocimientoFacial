"""Etapa 2: deteccion de rostros y recorte.

Se usa YuNet (OpenCV DNN) tanto para armar el dataset (scripts/capturar_rostros.py)
como en la aplicacion en vivo, de modo que los recortes de entrenamiento se
parezcan a los que el modelo vera en produccion.
"""
import urllib.request
from pathlib import Path

import cv2
import numpy as np

from config import (DETECTOR_RUTA, DETECTOR_URL, LADO_MAX_DETECCION, MARGEN_RECORTE,
                    TAMANO_ROSTRO, UMBRAL_DETECCION, ZOOM_ALINEADO)


def asegurar_modelo_detector(ruta: Path = DETECTOR_RUTA) -> Path:
    """Descarga el ONNX de YuNet la primera vez (~230 KB)."""
    ruta = Path(ruta)
    if not ruta.exists():
        ruta.parent.mkdir(parents=True, exist_ok=True)
        print(f"Descargando detector de rostros a {ruta} ...")
        urllib.request.urlretrieve(DETECTOR_URL, ruta)
    return ruta


class DetectorRostros:
    """Envoltura de cv2.FaceDetectorYN. Devuelve cajas (x, y, w, h, score)."""

    def __init__(self, umbral: float = UMBRAL_DETECCION, ruta: Path = DETECTOR_RUTA):
        self.detector = cv2.FaceDetectorYN.create(
            str(asegurar_modelo_detector(ruta)), "", (320, 320), umbral, 0.3, 5000
        )

    def detectar(self, frame_bgr: np.ndarray):
        """Lista de (x, y, w, h, score, puntos) en coordenadas del cuadro.

        `puntos` es un arreglo (5, 2): ojos, punta de la nariz y comisuras de la boca.
        """
        # YuNet detecta rostros de ~10 a 300 px: en videos grandes (1080p/4K) se detecta
        # sobre una copia reducida y las cajas se devuelven en la escala original.
        alto, ancho = frame_bgr.shape[:2]
        escala = min(1.0, LADO_MAX_DETECCION / max(alto, ancho))
        img = frame_bgr if escala == 1.0 else cv2.resize(
            frame_bgr, None, fx=escala, fy=escala, interpolation=cv2.INTER_AREA)
        self.detector.setInputSize((img.shape[1], img.shape[0]))
        _, caras = self.detector.detect(img)
        if caras is None:
            return []
        cajas = []
        for c in caras:
            x, y, w, h = (int(round(v / escala)) for v in c[:4])
            cajas.append((x, y, w, h, float(c[-1]), c[4:14].reshape(5, 2) / escala))
        return cajas


def recortar_rostro(frame_bgr: np.ndarray, caja, margen: float = MARGEN_RECORTE) -> np.ndarray:
    """Recorte CUADRADO centrado en la caja, ampliado por `margen`.

    Si el recorte se sale del cuadro se rellena replicando el borde. Es la misma
    funcion con la que se guarda el dataset; antes del modelo se alinea (ver alinear_rostro).
    """
    x, y, w, h = caja[:4]
    lado = int(round(max(w, h) * (1 + margen)))
    cx, cy = x + w / 2, y + h / 2
    x0, y0 = int(round(cx - lado / 2)), int(round(cy - lado / 2))
    x1, y1 = x0 + lado, y0 + lado

    alto, ancho = frame_bgr.shape[:2]
    pad_izq, pad_arr = max(0, -x0), max(0, -y0)
    pad_der, pad_aba = max(0, x1 - ancho), max(0, y1 - alto)
    recorte = frame_bgr[max(0, y0):min(alto, y1), max(0, x0):min(ancho, x1)]
    if recorte.size == 0:
        return np.zeros((lado, lado, 3), dtype=np.uint8)
    if pad_izq or pad_arr or pad_der or pad_aba:
        recorte = cv2.copyMakeBorder(
            recorte, pad_arr, pad_aba, pad_izq, pad_der, cv2.BORDER_REPLICATE
        )
    return recorte


# Posicion de referencia de los 5 puntos en una imagen de 112x112 (plantilla usada por ArcFace).
PLANTILLA = np.array([[38.2946, 51.6963], [73.5318, 51.5014], [56.0252, 71.7366],
                      [41.5493, 92.3655], [70.7299, 92.2041]], dtype=np.float32)


def alinear_rostro(frame_bgr: np.ndarray, puntos: np.ndarray, tamano: int = TAMANO_ROSTRO,
                   zoom: float = ZOOM_ALINEADO) -> np.ndarray:
    """Gira y escala el rostro para dejar ojos, nariz y boca siempre en el mismo sitio.

    `zoom` < 1 deja algo mas de contexto alrededor. El encuadre es mas ajustado que el de
    la caja ampliada: reduce (no elimina) la gorra, la ropa y el fondo.
    """
    destino = ((PLANTILLA - 56) * zoom + 56) * (tamano / 112)
    matriz, _ = cv2.estimateAffinePartial2D(puntos.astype(np.float32), destino.astype(np.float32),
                                            method=cv2.LMEDS)
    if matriz is None:
        return np.zeros((tamano, tamano, 3), dtype=np.uint8)
    return cv2.warpAffine(frame_bgr, matriz, (tamano, tamano), flags=cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_REPLICATE)


def alinear_recorte(detector: "DetectorRostros", img_bgr: np.ndarray, zoom: float = ZOOM_ALINEADO):
    """Alinea una imagen YA recortada (las del dataset). Devuelve None si no se detecta rostro."""
    borde = int(0.25 * max(img_bgr.shape[:2]))   # el detector necesita algo de aire alrededor
    ampliada = cv2.copyMakeBorder(img_bgr, borde, borde, borde, borde, cv2.BORDER_REPLICATE)
    caras = detector.detectar(ampliada)
    if not caras:
        return None
    return alinear_rostro(ampliada, max(caras, key=lambda c: c[2] * c[3])[5], zoom=zoom)
