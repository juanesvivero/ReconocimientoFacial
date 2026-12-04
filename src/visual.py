"""Etapa 4: visualizacion.

El texto se dibuja con Pillow (fuente del sistema, con tildes y suavizado) en pequenas
imagenes que se guardan en cache y se mezclan sobre el video: asi no se convierte el
cuadro completo en cada iteracion y no se pierden FPS.
"""
import math
from functools import lru_cache

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

# Colores en BGR
VERDE = (146, 214, 52)
CORAL = (92, 92, 244)
AMBAR = (36, 180, 250)
FONDO = (28, 22, 18)
BLANCO = (255, 255, 255)
GRIS = (190, 180, 170)

FUENTES = (
    "/System/Library/Fonts/Helvetica.ttc",                     # macOS
    "C:/Windows/Fonts/segoeui.ttf",                            # Windows
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",         # Linux
    "DejaVuSans.ttf",
    "Arial.ttf",
)


@lru_cache(maxsize=16)
def _fuente(tamano: int):
    for ruta in FUENTES:
        try:
            return ImageFont.truetype(ruta, tamano)
        except OSError:
            continue
    return ImageFont.load_default()


@lru_cache(maxsize=512)
def _texto(texto: str, tamano: int, color: tuple) -> np.ndarray:
    """Mascara BGRA del texto, lista para mezclar."""
    fuente = _fuente(tamano)
    x0, y0, x1, y1 = fuente.getbbox(texto)
    alto = int(tamano * 1.3)
    img = Image.new("L", (max(1, x1 - x0 + 2), alto), 0)
    ImageDraw.Draw(img).text((1 - x0, 0), texto, font=fuente, fill=255)
    capa = np.zeros((alto, img.width, 4), dtype=np.uint8)
    capa[..., :3] = color
    capa[..., 3] = np.asarray(img)
    return capa


def _pegar(frame: np.ndarray, capa: np.ndarray, x: int, y: int):
    alto, ancho = frame.shape[:2]
    h, w = capa.shape[:2]
    x0, y0, x1, y1 = max(0, x), max(0, y), min(ancho, x + w), min(alto, y + h)
    if x0 >= x1 or y0 >= y1:
        return
    c = capa[y0 - y:y1 - y, x0 - x:x1 - x]
    alfa = c[..., 3:4].astype(np.float32) / 255
    zona = frame[y0:y1, x0:x1]
    zona[:] = (c[..., :3] * alfa + zona * (1 - alfa)).astype(np.uint8)


def texto(frame, contenido, x, y, tamano, color=BLANCO) -> int:
    """Escribe con la esquina superior izquierda en (x, y). Devuelve el ancho."""
    capa = _texto(contenido, tamano, color)
    _pegar(frame, capa, x, y)
    return capa.shape[1]


def ancho_texto(contenido, tamano) -> int:
    return _texto(contenido, tamano, BLANCO).shape[1]


def panel(frame, x0, y0, x1, y1, radio=12, color=FONDO, opacidad=0.72):
    """Rectangulo redondeado semitransparente (solo procesa la zona afectada)."""
    alto, ancho = frame.shape[:2]
    x0, y0, x1, y1 = max(0, x0), max(0, y0), min(ancho, x1), min(alto, y1)
    w, h = x1 - x0, y1 - y0
    if w <= 1 or h <= 1:
        return
    r = max(0, min(radio, w // 2, h // 2))
    mascara = np.zeros((h, w), dtype=np.uint8)
    cv2.rectangle(mascara, (r, 0), (w - r - 1, h - 1), 255, -1)
    cv2.rectangle(mascara, (0, r), (w - 1, h - r - 1), 255, -1)
    for centro in ((r, r), (w - r - 1, r), (r, h - r - 1), (w - r - 1, h - r - 1)):
        cv2.circle(mascara, centro, r, 255, -1, cv2.LINE_AA)
    alfa = (mascara.astype(np.float32) / 255 * opacidad)[..., None]
    zona = frame[y0:y1, x0:x1]
    zona[:] = (zona * (1 - alfa) + np.array(color, np.float32) * alfa).astype(np.uint8)


def esquinas(frame, x, y, w, h, color, grosor):
    """Marco de esquinas redondeadas alrededor del rostro."""
    largo = max(14, int(min(w, h) * 0.22))
    r = max(6, largo // 2)
    for cx, cy, dx, dy, angulo in ((x, y, 1, 1, 180), (x + w, y, -1, 1, 270),
                                   (x + w, y + h, -1, -1, 0), (x, y + h, 1, -1, 90)):
        cv2.line(frame, (cx + dx * r, cy), (cx + dx * largo, cy), color, grosor, cv2.LINE_AA)
        cv2.line(frame, (cx, cy + dy * r), (cx, cy + dy * largo), color, grosor, cv2.LINE_AA)
        cv2.ellipse(frame, (cx + dx * r, cy + dy * r), (r, r), angulo, 0, 90, color, grosor, cv2.LINE_AA)


NOMBRES = {"carlos_parreno": "Carlos Parreño"}   # nombres que llevan tilde o ñ


def nombre_visible(etiqueta: str) -> str:
    return NOMBRES.get(etiqueta, etiqueta.replace("_", " ").title())


def escala_ui(frame) -> float:
    return max(0.75, min(2.0, frame.shape[0] / 720))


def _escaneo(frame, x, y, w, h, color, t):
    """Linea que recorre el rostro mientras todavia se esta analizando."""
    yl = y + int(h * (0.5 - 0.5 * math.cos(t * 3.5)))
    x0, x1 = max(0, x + 6), min(frame.shape[1], x + w - 6)
    y0, y1 = max(0, yl - 1), min(frame.shape[0], yl + 2)
    if x1 > x0 and y1 > y0:
        zona = frame[y0:y1, x0:x1]
        zona[:] = cv2.addWeighted(zona, 0.35, np.full_like(zona, color), 0.65, 0)


def rostro(frame, caja, etiqueta: str, confianza: float | None, estado: str,
           nivel: float = 0.0, aparicion: float = 1.0, t: float = 0.0):
    """estado: 'conocido' | 'desconocido' | 'analizando'.

    nivel: relleno animado de la barra (0-1). aparicion: 0-1, el marco se cierra sobre el rostro.
    """
    s = escala_ui(frame)
    x, y, w, h = (int(v) for v in caja)
    color = {"conocido": VERDE, "desconocido": CORAL}.get(estado, AMBAR)
    abre = int((1 - aparicion) ** 2 * 0.18 * w)
    esquinas(frame, x - abre, y - abre, w + 2 * abre, h + 2 * abre, color, max(2, int(3 * s)))
    if estado == "analizando":
        _escaneo(frame, x, y, w, h, color, t)

    nombre = "Analizando..." if estado == "analizando" else nombre_visible(etiqueta)
    detalle = "" if confianza is None else f"{confianza * 100:.1f}%"
    t1, t2, m = int(22 * s), int(16 * s), int(12 * s)
    ancho = max(ancho_texto(nombre, t1) + (ancho_texto(detalle, t2) + m if detalle else 0) + 2 * m, int(150 * s))
    alto = int(50 * s)
    px = int(np.clip(x + w / 2 - ancho / 2, 6, max(6, frame.shape[1] - ancho - 6)))
    py = y - alto - int(10 * s)
    if py < int(60 * s):                       # no cabe arriba (o taparia la barra superior)
        py = min(frame.shape[0] - alto - 6, y + h + int(10 * s))

    panel(frame, px, py, px + ancho, py + alto, radio=int(12 * s))
    texto(frame, nombre, px + m, py + int(7 * s), t1)
    if detalle:
        texto(frame, detalle, px + ancho - m - ancho_texto(detalle, t2), py + int(12 * s), t2, color)
    # barra de confianza
    bx0, bx1, by = px + m, px + ancho - m, py + alto - int(10 * s)
    grosor = max(2, int(4 * s))
    cv2.line(frame, (bx0, by), (bx1, by), (80, 70, 62), grosor, cv2.LINE_AA)
    if confianza is not None and nivel > 0.01:
        cv2.line(frame, (bx0, by), (bx0 + int((bx1 - bx0) * min(nivel, 1)), by), color, grosor, cv2.LINE_AA)


def panel_presentes(frame, personas):
    """Lista lateral. personas: [(miniatura BGR, nombre, detalle, estado)]."""
    if not personas:
        return
    s = escala_ui(frame)
    m, lado, fila, ancho = int(14 * s), int(48 * s), int(62 * s), int(250 * s)
    x0 = frame.shape[1] - ancho - m
    alto = int(40 * s) + fila * len(personas)
    panel(frame, x0, m, x0 + ancho, m + alto, radio=int(18 * s), opacidad=0.68)
    texto(frame, "En pantalla", x0 + m, m + int(11 * s), int(15 * s), GRIS)
    y = m + int(38 * s)
    for miniatura, nombre, detalle, estado in personas:
        color = {"conocido": VERDE, "desconocido": CORAL}.get(estado, AMBAR)
        cx, cy, r = x0 + m + lado // 2, y + lado // 2, lado // 2
        _avatar(frame, miniatura, cx, cy, r)
        cv2.circle(frame, (cx, cy), r, color, max(2, int(2 * s)), cv2.LINE_AA)
        tx = x0 + m + lado + int(12 * s)
        texto(frame, nombre, tx, y + int(3 * s), int(18 * s))
        texto(frame, detalle, tx, y + int(27 * s), int(14 * s), color)
        y += fila


def _avatar(frame, miniatura, cx, cy, r):
    """Pega el rostro recortado dentro de un circulo."""
    x0, y0, lado = cx - r, cy - r, 2 * r
    if miniatura is None or x0 < 0 or y0 < 0 or x0 + lado > frame.shape[1] or y0 + lado > frame.shape[0]:
        return
    img = cv2.resize(miniatura, (lado, lado), interpolation=cv2.INTER_AREA)
    mascara = np.zeros((lado, lado), np.uint8)
    cv2.circle(mascara, (r, r), r, 255, -1, cv2.LINE_AA)
    alfa = mascara.astype(np.float32)[..., None] / 255
    zona = frame[y0:y0 + lado, x0:x0 + lado]
    zona[:] = (img * alfa + zona * (1 - alfa)).astype(np.uint8)


def aviso(frame, contenido):
    """Mensaje breve centrado abajo."""
    s = escala_ui(frame)
    t = int(18 * s)
    ancho = ancho_texto(contenido, t) + int(40 * s)
    x0, y0 = (frame.shape[1] - ancho) // 2, frame.shape[0] - int(100 * s)
    panel(frame, x0, y0, x0 + ancho, y0 + int(40 * s), radio=int(20 * s), opacidad=0.8)
    texto(frame, contenido, x0 + int(20 * s), y0 + int(8 * s), t)


def barra_superior(frame, fps: float, rostros: int, reconocidos: int):
    s = escala_ui(frame)
    m, t, alto = int(14 * s), int(18 * s), int(40 * s)

    def chip(x, contenido, color_punto):
        ancho = ancho_texto(contenido, t) + int(40 * s)
        panel(frame, x, m, x + ancho, m + alto, radio=alto // 2)
        cv2.circle(frame, (x + int(18 * s), m + alto // 2), int(5 * s), color_punto, -1, cv2.LINE_AA)
        texto(frame, contenido, x + int(30 * s), m + int(8 * s), t)
        return x + ancho + int(8 * s)

    x = chip(m, f"{fps:.0f} FPS", VERDE if fps >= 10 else CORAL)
    x = chip(x, f"Rostros: {rostros}", AMBAR)
    chip(x, f"Reconocidos: {reconocidos}", VERDE)

    ayuda = "Q salir   M espejo   P panel   F pantalla completa"
    ta = int(14 * s)
    ancho = ancho_texto(ayuda, ta) + int(28 * s)
    y0 = frame.shape[0] - m - int(32 * s)
    panel(frame, m, y0, m + ancho, y0 + int(32 * s), radio=int(16 * s), opacidad=0.6)
    texto(frame, ayuda, m + int(14 * s), y0 + int(7 * s), ta, GRIS)
