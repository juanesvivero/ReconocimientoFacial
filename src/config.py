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
ANCHO_CAMARA = 640
ALTO_CAMARA = 480

UMBRAL_DETECCION = 0.7     # confianza minima del detector de rostros
LADO_MAX_DETECCION = 640   # el detector trabaja sobre una copia de este tamano maximo
MARGEN_RECORTE = 0.25      # ampliacion del recorte alrededor de la caja (25 %)
UMBRAL_RECONOCIMIENTO = None  # None -> usa el del checkpoint
RECONOCER_CADA = 2         # reconoce cada N cuadros y mantiene la etiqueta entre ellos
VENTANA_SUAVIZADO = 5      # cuadros promediados para que el nombre no parpadee
