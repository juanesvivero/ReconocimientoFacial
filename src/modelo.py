"""Arquitectura y preprocesamiento compartidos entre entrenamiento y aplicacion.

IMPORTANTE: `transform_evaluacion` es exactamente el pipeline de evaluacion del
notebook (Resize -> ToTensor -> Normalize con estadisticas de ImageNet).
"""
import torch.nn as nn
from torchvision import models, transforms

MEDIA_IMAGENET = [0.485, 0.456, 0.406]
STD_IMAGENET = [0.229, 0.224, 0.225]


def construir_modelo(arquitectura: str, num_clases: int, pretrained: bool = False, dropout: float = 0.3):
    """Carga un backbone de torchvision y reemplaza la cabeza por una de `num_clases`."""
    if arquitectura == "mobilenet_v3_large":
        w = models.MobileNet_V3_Large_Weights.IMAGENET1K_V2 if pretrained else None
        m = models.mobilenet_v3_large(weights=w)
        en = m.classifier[0].in_features
        m.classifier = nn.Sequential(
            nn.Linear(en, 512), nn.Hardswish(), nn.Dropout(dropout), nn.Linear(512, num_clases)
        )
    elif arquitectura == "efficientnet_b0":
        w = models.EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None
        m = models.efficientnet_b0(weights=w)
        m.classifier = nn.Sequential(nn.Dropout(dropout), nn.Linear(m.classifier[1].in_features, num_clases))
    elif arquitectura == "resnet18":
        w = models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        m = models.resnet18(weights=w)
        m.fc = nn.Sequential(nn.Dropout(dropout), nn.Linear(m.fc.in_features, num_clases))
    else:
        raise ValueError(f"Arquitectura no soportada: {arquitectura}")
    return m


def transform_evaluacion(tamano: int = 224):
    """Pipeline de evaluacion (sin aumentos). Debe ser identico en notebook y app."""
    return transforms.Compose([
        transforms.Resize((tamano, tamano)),
        transforms.ToTensor(),
        transforms.Normalize(MEDIA_IMAGENET, STD_IMAGENET),
    ])
