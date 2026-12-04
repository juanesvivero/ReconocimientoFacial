"""Aplicacion de reconocimiento facial en vivo (cuatro etapas por cuadro).

1. Captura        -> cv2.VideoCapture
2. Deteccion      -> detector.DetectorRostros + recortar_rostro
3. Reconocimiento -> reconocedor.Reconocedor (fine-tuning), con umbral de 'Desconocido'
4. Visualizacion  -> cajas, nombre, confianza y FPS

La camara se lee en un hilo (siempre el cuadro mas reciente) y el reconocimiento corre en otro,
de modo que el video no se traba mientras la red calcula. Deteccion y dibujo van en el principal.

Uso:  python src/app.py --modelo models/modelo_rostros.pt --camara 0
Teclas: q/Esc salir, m espejo, p panel lateral, f pantalla completa.
"""
import argparse
import threading
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np

import config
import visual
from detector import DetectorRostros, recortar_rostro
from reconocedor import DESCONOCIDO, Reconocedor


class Pista:
    """Un rostro seguido entre cuadros: guarda las ultimas probabilidades para suavizar."""

    def __init__(self, caja, ventana):
        self.caja = caja
        self.caja_suave = np.array(caja[:4], dtype=float)  # solo para dibujar sin temblores
        self.historial = deque(maxlen=ventana)
        self.etiqueta, self.confianza = DESCONOCIDO, 0.0
        self.sin_ver = 0
        self.nacida = time.perf_counter()
        self.dibujada = self.nacida
        self.nivel = 0.0           # barra de confianza animada
        self.miniatura = None      # recorte para el panel lateral (solo en memoria)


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


class Camara:
    """Lee la camara en segundo plano y entrega siempre el cuadro mas reciente (sin retraso acumulado)."""

    def __init__(self, indice, ancho, alto):
        self.cap = cv2.VideoCapture(indice)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, ancho)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, alto)
        if not self.cap.isOpened():
            raise SystemExit(f"No se pudo abrir la camara {indice}")
        self.cond = threading.Condition()
        self.frame, self.numero, self.activa = None, 0, True
        self.hilo = threading.Thread(target=self._leer, daemon=True)
        self.hilo.start()

    def _leer(self):
        while self.activa:
            ok, frame = self.cap.read()
            with self.cond:
                if ok:
                    self.frame, self.numero = frame, self.numero + 1
                else:
                    self.activa = False
                self.cond.notify_all()

    def siguiente(self, ultimo):
        """Espera un cuadro posterior a `ultimo`. Devuelve (numero, frame) o (ultimo, None)."""
        with self.cond:
            self.cond.wait_for(lambda: self.numero > ultimo or not self.activa, timeout=5)
            if self.numero > ultimo:
                return self.numero, self.frame
            return ultimo, None

    def cerrar(self):
        self.activa = False
        self.hilo.join(timeout=2)
        self.cap.release()


def reconocer(reconocedor, pistas, recortes):
    """Se ejecuta en el hilo de reconocimiento: un solo batch para todos los rostros."""
    for p, probs in zip(pistas, reconocedor.probabilidades(recortes)):
        p.historial.append(probs)
        p.etiqueta, p.confianza = reconocedor.decidir(
            np.median(p.historial, axis=0), anterior=p.etiqueta)  # mediana de los ultimos


def estado_de(pista):
    if len(pista.historial) < 3:
        return "analizando"
    return "desconocido" if pista.etiqueta == DESCONOCIDO else "conocido"


def dibujar(frame, pista, espejo=False):
    # El suavizado depende del tiempo transcurrido, asi se ve igual a 15 o a 30 FPS.
    ahora = time.perf_counter()
    dt, pista.dibujada = ahora - pista.dibujada, ahora
    paso = 1 - np.exp(-dt / 0.06)
    pista.caja_suave += paso * (np.array(pista.caja[:4], dtype=float) - pista.caja_suave)
    estado = estado_de(pista)
    objetivo = 0.0 if estado == "analizando" else pista.confianza
    pista.nivel += (1 - np.exp(-dt / 0.15)) * (objetivo - pista.nivel)
    x, y, w, h = pista.caja_suave
    if espejo:
        x = frame.shape[1] - x - w
    visual.rostro(frame, (x, y, w, h), pista.etiqueta, None if estado == "analizando" else pista.confianza,
                  estado, nivel=pista.nivel, aparicion=min(1.0, (ahora - pista.nacida) / 0.3), t=ahora)


def fila_panel(pista, espejo):
    estado = estado_de(pista)
    if estado == "analizando":
        nombre, detalle = "Analizando...", "un momento"
    else:
        nombre = visual.nombre_visible(pista.etiqueta)
        detalle = f"{pista.confianza * 100:.1f}% de confianza"
    mini = pista.miniatura
    if mini is not None and espejo:
        mini = cv2.flip(mini, 1)
    return mini, nombre, detalle, estado


def parsear():
    p = argparse.ArgumentParser(description="Reconocimiento facial en vivo")
    p.add_argument("--modelo", default=str(config.MODELO_RUTA), help="ruta al .pt exportado")
    p.add_argument("--camara", type=int, default=config.CAMARA_INDICE, help="indice de la camara")
    p.add_argument("--umbral", type=float, default=config.UMBRAL_RECONOCIMIENTO,
                   help="umbral de confianza para 'Desconocido' (por defecto el del modelo)")
    p.add_argument("--umbral-mantener", type=float, default=config.UMBRAL_MANTENER,
                   help="confianza para conservar un nombre ya asignado")
    p.add_argument("--umbral-deteccion", type=float, default=config.UMBRAL_DETECCION)
    p.add_argument("--margen", type=float, default=config.MARGEN_RECORTE)
    p.add_argument("--cada", type=int, default=config.RECONOCER_CADA,
                   help="minimo de cuadros entre reconocimientos (1 = tan seguido como se pueda)")
    p.add_argument("--ventana", type=int, default=config.VENTANA_SUAVIZADO)
    p.add_argument("--ancho", type=int, default=config.ANCHO_CAMARA)
    p.add_argument("--alto", type=int, default=config.ALTO_CAMARA)
    p.add_argument("--sin-espejo", action="store_true", help="mostrar la imagen sin efecto espejo")
    return p.parse_args()


def main():
    a = parsear()
    reconocedor = Reconocedor(a.modelo, a.umbral, a.umbral_mantener)
    detector = DetectorRostros(a.umbral_deteccion)
    for n_caras in range(1, 5):   # calentamiento: evita tirones la primera vez que aparece cada rostro
        reconocedor.probabilidades([np.zeros((224, 224, 3), np.uint8)] * n_caras)
    camara = Camara(a.camara, a.ancho, a.alto)
    print(f"Clases: {reconocedor.clases} | umbral: {reconocedor.umbral:.3f} "
          f"(mantener {reconocedor.umbral_mantener:.3f}) | dispositivo: {reconocedor.dispositivo}")

    ventana = "Reconocimiento facial"
    cv2.namedWindow(ventana, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
    pistas, tiempos = [], deque(maxlen=30)
    trabajo, ultimo, ultimo_envio = None, 0, -a.cada
    espejo, completa, primero = not a.sin_espejo, False, True
    ver_panel = True

    with ThreadPoolExecutor(max_workers=1) as hilo_reconocimiento:
        while True:
            ultimo, frame = camara.siguiente(ultimo)              # 1. captura
            if frame is None:
                break
            activas = asociar(pistas, detector.detectar(frame), a.ventana)   # 2. deteccion

            if trabajo is not None and trabajo.done():            # 3. reconocimiento
                trabajo.result()                                  # propaga errores del hilo
                trabajo = None
            if trabajo is None and activas and ultimo - ultimo_envio >= a.cada:
                recortes = [recortar_rostro(frame, p.caja, a.margen).copy() for p in activas]
                for p, recorte in zip(activas, recortes):
                    p.miniatura = recorte
                trabajo = hilo_reconocimiento.submit(reconocer, reconocedor, list(activas), recortes)
                ultimo_envio = ultimo

            vista = cv2.flip(frame, 1) if espejo else frame.copy()   # 4. visualizacion
            visibles = [p for p in pistas if p.sin_ver <= 2]     # tolera fallos breves del detector
            if ver_panel:                                         # de izquierda a derecha; va debajo de las tarjetas
                orden = sorted(visibles, key=lambda p: p.caja[0], reverse=espejo)
                visual.panel_presentes(vista, [fila_panel(p, espejo) for p in orden[:5]])
            for p in visibles:
                dibujar(vista, p, espejo)
            tiempos.append(time.perf_counter())
            fps = (len(tiempos) - 1) / (tiempos[-1] - tiempos[0]) if len(tiempos) > 1 else 0.0
            visual.barra_superior(vista, fps, len(visibles),
                                  sum(estado_de(p) == "conocido" for p in visibles))
            if not visibles:
                visual.aviso(vista, "Buscando rostros...")
            cv2.imshow(ventana, vista)
            if primero:
                cv2.resizeWindow(ventana, vista.shape[1], vista.shape[0])
                primero = False

            tecla = cv2.waitKey(1) & 0xFF
            if tecla in (ord("q"), 27) or cv2.getWindowProperty(ventana, cv2.WND_PROP_VISIBLE) < 1:
                break
            if tecla == ord("m"):
                espejo = not espejo
            if tecla == ord("p"):
                ver_panel = not ver_panel
            if tecla == ord("f"):
                completa = not completa
                cv2.setWindowProperty(ventana, cv2.WND_PROP_FULLSCREEN,
                                      cv2.WINDOW_FULLSCREEN if completa else cv2.WINDOW_NORMAL)
    camara.cerrar()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
