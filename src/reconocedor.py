"""Etapa 3: carga del modelo, preprocesamiento y reconocimiento con umbral."""
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image

from config import MARGEN_RECORTE, TAMANO_ROSTRO
from detector import alinear_rostro, recortar_rostro
from modelo import construir_modelo, transform_evaluacion

DESCONOCIDO = "Desconocido"


def elegir_dispositivo() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


class Reconocedor:
    """Compara cada rostro con cada persona; 'Desconocido' si la similitud < umbral."""

    def __init__(self, ruta_modelo: Path, umbral: float | None = None, umbral_mantener: float | None = None,
                 histeresis: float = 0.03):
        ruta_modelo = Path(ruta_modelo)
        if not ruta_modelo.exists():
            raise FileNotFoundError(
                f"No se encontro el modelo en {ruta_modelo}. Descargalo de la carpeta de Drive "
                "compartida (ver README) y colocalo en models/."
            )
        self.dispositivo = elegir_dispositivo()
        ckpt = torch.load(ruta_modelo, map_location="cpu", weights_only=True)
        if ckpt.get("arch") != "inception_resnet_v1":
            raise ValueError(f"{ruta_modelo} es de una version anterior. Usa el modelo nuevo (ver README).")
        self.clases = ckpt["classes"]
        self.alineado = ckpt.get("alineado", True)   # preparacion del rostro con la que se entreno
        self.umbral = umbral if umbral is not None else ckpt["threshold"]
        # Histeresis: para conservar un nombre ya asignado basta un umbral algo menor.
        mantener = umbral_mantener if umbral_mantener is not None else self.umbral - histeresis
        self.umbral_mantener = min(mantener, self.umbral)
        self.modelo = construir_modelo(ckpt["arch"], len(self.clases))
        self.modelo.load_state_dict(ckpt["state_dict"])
        self.modelo.to(self.dispositivo).eval()
        self.transform = transform_evaluacion(ckpt["arch"])

    def preparar_rostro(self, frame_bgr: np.ndarray, caja) -> np.ndarray:
        """Deja el rostro detectado igual que en el entrenamiento de este modelo."""
        if self.alineado:
            return alinear_rostro(frame_bgr, caja[5])
        recorte = recortar_rostro(frame_bgr, caja, MARGEN_RECORTE)
        return cv2.resize(recorte, (TAMANO_ROSTRO, TAMANO_ROSTRO), interpolation=cv2.INTER_AREA)

    def preprocesar(self, rostro_bgr: np.ndarray) -> torch.Tensor:
        rgb = cv2.cvtColor(rostro_bgr, cv2.COLOR_BGR2RGB)
        return self.transform(Image.fromarray(rgb))

    @torch.inference_mode()
    def similitudes(self, rostros_bgr: list[np.ndarray]) -> np.ndarray:
        """Similitud de cada rostro preparado con cada persona, en un solo batch. Forma (N, num_clases)."""
        if not rostros_bgr:
            return np.zeros((0, len(self.clases)), dtype=np.float32)
        lote = torch.stack([self.preprocesar(r) for r in rostros_bgr]).to(self.dispositivo)
        return self.modelo.similitudes(lote).cpu().numpy()

    def decidir(self, similitudes: np.ndarray, anterior: str | None = None) -> tuple[str, float]:
        """Aplica el umbral a un vector de similitudes (posiblemente suavizado)."""
        i = int(np.argmax(similitudes))
        confianza = float(np.clip(similitudes[i], 0, 1))
        umbral = self.umbral_mantener if self.clases[i] == anterior else self.umbral
        if confianza < umbral:
            return DESCONOCIDO, confianza
        return self.clases[i], confianza
