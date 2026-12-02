# Reconocimiento de personas en video en vivo

Aplicación que detecta rostros en el video de una cámara web e identifica a cuál integrante del equipo pertenece cada uno (o muestra **«Desconocido»**). El reconocimiento usa una CNN preentrenada en ImageNet ajustada con *fine-tuning*.

**Asignatura:** Análisis, Procesamiento y Aplicación de IA · Séptimo A · PUCE Sede Ambato · Docente: Ing. Alex Mora Parra, Mgtr.

## Integrantes
- *(COMPLETAR nombre 1)*
- *(COMPLETAR nombre 2)*
- *(COMPLETAR nombre 3)*

## Arquitectura del sistema
```
Cámara ──► 1. Captura ──► 2. Detección ──► 3. Reconocimiento ──► 4. Visualización
           OpenCV         YuNet (OpenCV    CNN fine-tuned +      caja + nombre +
           VideoCapture   DNN) + recorte   umbral de confianza   confianza + FPS
                          cuadrado +25 %   (suavizado 5 cuadros)
```
| Módulo | Función |
|---|---|
| `src/detector.py` | Detección con YuNet y recorte del rostro (mismo código para dataset y app) |
| `src/modelo.py` | Arquitectura y preprocesamiento (idéntico al de evaluación del notebook) |
| `src/reconocedor.py` | Carga del `.pt`, predicción por lotes y umbral de «Desconocido» |
| `src/app.py` | Captura, seguimiento por IoU, suavizado, dibujo y FPS |
| `src/config.py` | Parámetros por defecto |
| `scripts/capturar_rostros.py` | Extrae rostros de un video/cámara para armar el dataset |
| `notebooks/entrenamiento.ipynb` | Entrenamiento, experimentos A/B, umbral, Grad-CAM y exportación (Colab) |

Preprocesamiento (igual en entrenamiento y app): recorte cuadrado con 25 % de margen → `Resize 224×224` → `ToTensor` → `Normalize` (media/desv. de ImageNet).

## Modelo y resultados principales
*(COMPLETAR con los números reales del notebook)*

| Dato | Valor |
|---|---|
| Arquitectura | MobileNetV3-Large (ImageNet-1k) — *confirmar según experimento 4* |
| Estrategia | cabeza + últimos bloques descongelados, LR 1e-3 / 1e-4 |
| Exactitud en test | ... |
| Umbral de «Desconocido» | ... |
| Registrados rechazados / desconocidos aceptados | ... / ... |
| FPS en el equipo del grupo | ... |

## Instalación
Requiere Python 3.10–3.12 y una cámara web.
```bash
git clone <URL-DEL-REPOSITORIO>
cd reconocimiento-personas
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### Descargar el modelo entrenado
El modelo **no está en el repositorio** (ver Privacidad). Descarga `modelo_rostros.pt` de la carpeta de Drive compartida con el docente: **(COMPLETAR enlace)** y colócalo en:
```
models/modelo_rostros.pt
```
El detector de rostros (`face_detection_yunet.onnx`, ~230 KB) se descarga solo la primera vez que se ejecuta la app.

## Ejecución
```bash
python src/app.py                                   # valores por defecto
python src/app.py --camara 1 --umbral 0.8           # otra cámara / otro umbral
python src/app.py --modelo ruta/a/modelo.pt --cada 3
```
Opciones: `--modelo`, `--camara`, `--umbral`, `--umbral-deteccion`, `--margen`, `--cada` (reconocer cada N cuadros), `--ventana` (cuadros del suavizado), `--ancho`, `--alto`. Tecla **`q`** para salir. Los valores por defecto están en `src/config.py`.

### Armar tu propio dataset
```bash
python scripts/capturar_rostros.py --video juan_dia1.mp4 --persona juan --sesion dia1
python scripts/capturar_rostros.py --camara 0 --persona ana --sesion dia2 --segundos 45
python scripts/capturar_rostros.py --video otros.mp4 --persona desconocidos --sesion s1
```
Genera `data/raw/<persona>/<sesion>/*.jpg`. Cada grabación es una **sesión** (`dia1`, `dia2`, …; mínimo 2 videos por persona). El notebook usa el último video como test, los anteriores para entrenar y el 20 % final de cada uno como validación. Las fotos sueltas (`--fotos carpeta --sesion fotos`) solo se usan para entrenar.

Los rostros extra del curso se preparan con:
```bash
python scripts/preparar_extra.py --entrada ../dataset --salida data/extra
```

## Video demostrativo
**(COMPLETAR enlace de YouTube no listado / Drive)**

## Limitaciones conocidas
- Solo reconoce a las personas con las que se entrenó; agregar una persona exige recapturar y reentrenar.
- Sensible a rostros muy pequeños, de perfil, con oclusión fuerte o con iluminación muy distinta a la del dataset.
- Un umbral único no elimina por completo los falsos positivos con personas parecidas.
- No incluye detección de suplantación (foto/pantalla).
- *(COMPLETAR con lo observado en las pruebas en vivo)*

## Privacidad y protección de datos
Los rostros son **datos biométricos sensibles** (Ley Orgánica de Protección de Datos Personales del Ecuador). El dataset se construyó solo con personas que firmaron un consentimiento informado de uso académico y **se eliminará al cierre del periodo**. Por eso las imágenes y el modelo entrenado (`.pt`) **no se publican en este repositorio** (excluidos en `.gitignore`) y se comparten únicamente con el docente por Drive.
