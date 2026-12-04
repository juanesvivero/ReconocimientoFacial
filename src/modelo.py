"""Arquitectura y preprocesamiento compartidos entre entrenamiento y aplicacion.

La red es: backbone preentrenado -> vector (embedding) de norma 1 -> cabeza coseno.
La cabeza guarda un vector por persona; la similitud coseno entre el rostro y ese
vector sirve para elegir el nombre y para rechazar a los desconocidos.

IMPORTANTE: `transform_evaluacion` es exactamente el pipeline que usa el notebook.
"""
import torch
from torch import nn
from torch.nn import functional as F
from torchvision import models, transforms

from facenet import InceptionResnetV1, cargar_pesos_vggface2

# Normalizacion y tamano de entrada que exige cada backbone preentrenado
PREPROCESO = {
    "inception_resnet_v1": {"tamano": 160, "media": [127.5 / 255] * 3, "std": [128 / 255] * 3},
    "mobilenet_v3_large": {"tamano": 224, "media": [0.485, 0.456, 0.406], "std": [0.229, 0.224, 0.225]},
}
ESCALA_COSENO = 16.0   # multiplica la similitud antes del softmax (solo durante el entrenamiento)


class MobileNetEmbedding(nn.Module):
    """MobileNetV3-Large (ImageNet) sin clasificador. Solo se usa en el experimento de comparacion."""

    def __init__(self, pretrained: bool):
        super().__init__()
        w = models.MobileNet_V3_Large_Weights.IMAGENET1K_V2 if pretrained else None
        base = models.mobilenet_v3_large(weights=w)
        self.features, self.pool = base.features, base.avgpool

    def forward(self, x):
        return F.normalize(self.pool(self.features(x)).flatten(1), dim=1)


class RedRostros(nn.Module):
    def __init__(self, backbone: nn.Module, dim: int, num_clases: int):
        super().__init__()
        self.backbone = backbone
        self.pesos = nn.Parameter(F.normalize(torch.randn(num_clases, dim), dim=1))  # un vector por persona

    def similitudes(self, x):
        """Similitud coseno (-1 a 1) de cada imagen con cada persona."""
        return self.backbone(x) @ F.normalize(self.pesos, dim=1).T

    def forward(self, x):
        return ESCALA_COSENO * self.similitudes(x)


def construir_modelo(arquitectura: str, num_clases: int, pretrained: bool = False, ruta_pesos=None):
    if arquitectura == "inception_resnet_v1":
        backbone = InceptionResnetV1()
        if pretrained:
            cargar_pesos_vggface2(backbone, ruta_pesos)
        return RedRostros(backbone, 512, num_clases)
    if arquitectura == "mobilenet_v3_large":
        return RedRostros(MobileNetEmbedding(pretrained), 960, num_clases)
    raise ValueError(f"Arquitectura no soportada: {arquitectura}")


def transform_evaluacion(arquitectura: str = "inception_resnet_v1"):
    """Pipeline de evaluacion (sin aumentos). Debe ser identico en notebook y app."""
    c = PREPROCESO[arquitectura]
    return transforms.Compose([
        transforms.Resize((c["tamano"], c["tamano"])),
        transforms.ToTensor(),
        transforms.Normalize(c["media"], c["std"]),
    ])
