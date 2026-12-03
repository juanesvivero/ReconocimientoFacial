"""Etapa 3: carga del modelo, preprocesamiento y prediccion con umbral."""
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image

from modelo import construir_modelo, transform_evaluacion

DESCONOCIDO = "Desconocido"
CLASE_OTROS = "otros"  # debe coincidir con OTROS del notebook


def elegir_dispositivo() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


class Reconocedor:
    """Clasifica recortes de rostro y devuelve 'Desconocido' si la confianza < umbral."""

    def __init__(self, ruta_modelo: Path, umbral: float | None = None, umbral_mantener: float | None = None):
        ruta_modelo = Path(ruta_modelo)
        if not ruta_modelo.exists():
            raise FileNotFoundError(
                f"No se encontro el modelo en {ruta_modelo}. Descargalo de la carpeta de Drive "
                "compartida (ver README) y colocalo en models/."
            )
        self.dispositivo = elegir_dispositivo()
        ckpt = torch.load(ruta_modelo, map_location="cpu", weights_only=False)
        self.clases = ckpt["classes"]
        self.tamano = ckpt["input_size"]
        self.umbral = umbral if umbral is not None else ckpt["threshold"]
        # Histeresis: para conservar un nombre ya asignado basta un umbral algo menor.
        self.umbral_mantener = min(umbral_mantener or self.umbral, self.umbral)
        self.modelo = construir_modelo(ckpt["arch"], len(self.clases), pretrained=False)
        self.modelo.load_state_dict(ckpt["state_dict"])
        self.modelo.to(self.dispositivo).eval()
        self.transform = transform_evaluacion(self.tamano)

    def preprocesar(self, recorte_bgr: np.ndarray) -> torch.Tensor:
        rgb = cv2.cvtColor(recorte_bgr, cv2.COLOR_BGR2RGB)
        return self.transform(Image.fromarray(rgb))

    @torch.inference_mode()
    def probabilidades(self, recortes_bgr: list[np.ndarray]) -> np.ndarray:
        """Softmax de cada recorte, en un solo batch. Forma (N, num_clases)."""
        if not recortes_bgr:
            return np.zeros((0, len(self.clases)), dtype=np.float32)
        lote = torch.stack([self.preprocesar(r) for r in recortes_bgr]).to(self.dispositivo)
        return torch.softmax(self.modelo(lote), dim=1).cpu().numpy()

    def decidir(self, probs: np.ndarray, anterior: str | None = None) -> tuple[str, float]:
        """Aplica el umbral a un vector de probabilidades (posiblemente suavizado)."""
        i = int(np.argmax(probs))
        confianza = float(probs[i])
        # 'otros' es la clase de relleno entrenada con rostros no registrados -> Desconocido
        umbral = self.umbral_mantener if self.clases[i] == anterior else self.umbral
        if self.clases[i] == CLASE_OTROS or confianza < umbral:
            return DESCONOCIDO, confianza
        return self.clases[i], confianza
