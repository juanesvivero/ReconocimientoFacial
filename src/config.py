"""Parametros por defecto de la aplicacion.

Se pueden sobreescribir con argumentos de linea de comandos (ver app.py --help).
Los valores de MODELO_RUTA / UMBRAL salen del checkpoint exportado en el notebook;
el umbral de la linea de comandos, si se indica, tiene prioridad.
"""
from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent

MODELO_RUTA = RAIZ / "models" / "modelo_rostros.pt"   # descargado de Drive
DETECTOR_RUTA = RAIZ / "models" / "face_detection_yunet.onnx"  # se descarga solo
DETECTOR_URL = (
    "https://github.com/opencv/opencv_zoo/raw/main/models/"
    "face_detection_yunet/face_detection_yunet_2023mar.onnx"
)

CAMARA_INDICE = 0
ANCHO_CAMARA = 1280
ALTO_CAMARA = 720

UMBRAL_DETECCION = 0.7     # confianza minima del detector de rostros
LADO_MAX_DETECCION = 640   # el detector trabaja sobre una copia de este tamano maximo
MARGEN_RECORTE = 0.25      # ampliacion del recorte alrededor de la caja (25 %)
# Ajustados tras la prueba en vivo (ver README): el 0.997 del checkpoint hacia parpadear el nombre.
UMBRAL_RECONOCIMIENTO = 0.99  # confianza para ASIGNAR un nombre (None -> usa el del checkpoint)
UMBRAL_MANTENER = 0.95        # confianza para CONSERVAR el nombre ya asignado (histeresis)
RECONOCER_CADA = 2         # minimo de cuadros entre reconocimientos; la etiqueta se mantiene entre ellos
VENTANA_SUAVIZADO = 15     # reconocimientos de los que se toma la mediana, para que no parpadee
