# Reconocimiento de personas en video en vivo

Aplicación que detecta rostros en el video de una cámara web e identifica a cuál integrante del equipo pertenece cada uno (o muestra **«Desconocido»**). El reconocimiento usa FaceNet (Inception-ResNet-V1 preentrenado en rostros, VGGFace2) ajustado con *fine-tuning*.

**Asignatura:** Análisis, Procesamiento y Aplicación de IA · Séptimo A · PUCE Sede Ambato · Docente: Ing. Alex Mora Parra, Mgtr.

## Integrantes
- Juan Esteban
- Carlos Ortega

Personas adicionales registradas con consentimiento: Carlos Parreño y Richard.

## Arquitectura del sistema
```
Cámara ──► 1. Captura ──► 2. Detección ──► 3. Reconocimiento ──► 4. Visualización
           OpenCV         YuNet (OpenCV    FaceNet fine-tuned +  caja + nombre +
           VideoCapture   DNN) + recorte   similitud coseno y    confianza + FPS
                          cuadrado +25 %   umbral (mediana 15)
```
| Módulo | Función |
|---|---|
| `src/detector.py` | Detección con YuNet, recorte y alineado opcional del rostro (mismo código para entrenamiento y app) |
| `src/facenet.py` | Arquitectura Inception-ResNet-V1 (de `timesler/facenet-pytorch`, licencia MIT) |
| `src/modelo.py` | Cabeza coseno y preprocesamiento (idéntico al de evaluación del notebook) |
| `src/reconocedor.py` | Carga del `.pt`, similitudes por lotes y umbral de «Desconocido» |
| `src/app.py` | Captura (hilo propio), seguimiento por IoU, reconocimiento en segundo plano y FPS |
| `src/visual.py` | Interfaz: marcos animados, tarjetas de nombre y confianza, panel de personas y barra de estado |
| `src/config.py` | Parámetros por defecto |
| `scripts/capturar_rostros.py` | Extrae rostros de un video/cámara para armar el dataset |
| `notebooks/entrenamiento.ipynb` | Entrenamiento, experimentos A/B, umbral, Grad-CAM y exportación (Colab) |

Preprocesamiento (igual en entrenamiento y app): detectar → recorte cuadrado con 25 % de margen → 160×160 → `(x − 127.5) / 128`. El alineado por puntos faciales se probó (experimento E3) y no mejoró.

La **confianza** que se muestra es la similitud coseno (0–100 %) entre el rostro y la persona más parecida; no es una probabilidad. Valores de 60–85 % son normales para una persona registrada.

## Modelo y resultados principales
| Dato | Valor |
|---|---|
| Arquitectura | Inception-ResNet-V1 preentrenado en VGGFace2, 23,5 M de parámetros, cabeza coseno |
| Estrategia | se afinan `repeat_3`, `block8` y la última capa; AdamW, LR 1e-3 / 2e-5, coseno, early stopping |
| Exactitud en test (videos no vistos) | **99,4 %** sin umbral · **94,9 %** con umbral |
| Registrados rechazados en test | 5,1 % de los cuadros |
| Desconocidos reales aceptados en evaluación | 3,4 % modelo evaluado · 0 % modelo de la app (2 personas; ver limitaciones) |
| Webcam de Juan Esteban (no usada para entrenar) | 100 % reconocido, con y sin gorra |
| FPS en el equipo del grupo | **30 FPS** (mediana, 1280×720, un rostro; Intel Core i7-13620H, inferencia en CPU) |

**Por qué se cambió el modelo.** La primera versión (MobileNetV3 de ImageNet) llegaba a 78,8 % en test, confundía a las personas que llevaban gorra y fallaba con la webcam. En el experimento E2 ese backbone solo reconoce al 42 % de los registrados si se exige aceptar ≤ 5 % de desconocidos, frente a 98–99 % del modelo de rostros.

**Umbral.** Punto medio entre el desconocido de calibración más parecido y el 5 % más bajo de los registrados de validación. Se adoptó esta regla después de ver que la primera (la mínima que cumplía calibración) aceptaba cerca del 20 % de los desconocidos de evaluación; por eso la cifra de desconocidos no es una medida totalmente independiente.

El modelo de la aplicación (`modelo_rostros.pt`) se entrena con los videos y fotos de las 4 personas; las métricas de test corresponden al modelo evaluado (`modelo_evaluado.pt`).

## Instalación
Requiere Python 3.10–3.12 y una cámara web.
```bash
git clone https://github.com/juanesvivero/ReconocimientoFacial.git
cd ReconocimientoFacial
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```
En Windows (PowerShell), sin activar el entorno, desde la carpeta del proyecto:
```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe src\app.py
```

### Descargar el modelo entrenado
El modelo **no está en el repositorio** (ver Privacidad). Descarga `modelo_rostros.pt` de la carpeta de Drive compartida solo con el docente (el enlace se entrega en el aula virtual) y colócalo en:
```
models/modelo_rostros.pt
```
El detector de rostros (`face_detection_yunet.onnx`, ~230 KB) se descarga solo la primera vez que se ejecuta la app. El notebook descarga además, una sola vez, los pesos VGGFace2 (~107 MB).

## Ejecución
```bash
python src/app.py                                   # valores por defecto
python src/app.py --camara 1 --umbral 0.55          # otra cámara / otro umbral
python src/app.py --modelo ruta/a/modelo.pt --cada 3
```
Opciones: `--modelo`, `--camara`, `--umbral`, `--umbral-mantener`, `--umbral-deteccion`, `--cada` (mínimo de cuadros entre reconocimientos), `--ventana` (reconocimientos del suavizado), `--ancho`, `--alto`. `--sin-espejo` muestra la imagen sin reflejar. Teclas: **`q`**/Esc salir, **`m`** espejo, **`p`** panel de personas en pantalla, **`f`** pantalla completa. La cámara se pide a 1280×720.

Para no trabar el video, la cámara y el reconocimiento corren en hilos separados; el contador de FPS mide los cuadros mostrados (con detección), no la frecuencia de reconocimiento. Los valores por defecto están en `src/config.py`.

### Armar tu propio dataset
```bash
python scripts/capturar_rostros.py --video juan_dia1.mp4 --persona juan --sesion dia1
python scripts/capturar_rostros.py --camara 0 --persona ana --sesion dia2 --segundos 45
python scripts/capturar_rostros.py --video otros.mp4 --persona desconocidos --sesion s1
```
Genera `data/raw/<persona>/<sesion>/*.jpg`. Cada grabación es una **sesión** (`dia1`, `dia2`, …; mínimo 2 videos por persona). El reparto por sesión (entrenamiento, validación y prueba) está definido en la sección 1 del notebook. Las fotos sueltas (`--fotos carpeta --sesion fotos`) solo se usan para entrenar.

Los rostros extra del curso se preparan con:
```bash
python scripts/preparar_extra.py --entrada ../dataset --salida data/extra
```

## Video demostrativo
El video muestra a personas identificables, por eso su enlace no se publica aquí: se entrega al docente en el aula virtual.

## Limitaciones conocidas
- Solo reconoce a las personas con las que se entrenó.
- Rostros muy pequeños, tapados, movidos o de perfil pueden salir como «Desconocido».
- Pocas sesiones por persona y solo una persona con prueba de webcam.
- Pocas personas no registradas (4): puede haber parecidos que superen el umbral.
- No detecta suplantación (foto o pantalla).

## Privacidad y protección de datos
Los rostros son **datos biométricos sensibles** (Ley Orgánica de Protección de Datos Personales del Ecuador). El dataset se construyó solo con personas que firmaron un consentimiento informado de uso académico y **se eliminará al cierre del periodo**. Por eso las imágenes y el modelo entrenado (`.pt`) **no se publican en este repositorio** (excluidos en `.gitignore`) y se comparten únicamente con el docente por Drive.
