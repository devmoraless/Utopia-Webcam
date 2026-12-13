# La Utopía que te habla — UTOPÍA Cuauhtlán

Pantalla interactiva para la inauguración: cuenta cuántas **personas distintas** han visitado la Utopía en el día ("Hoy nos han visitado N") y les da la bienvenida con voz. Si alguien **saluda con la mano**, el ajolote le regresa el saludo; si alguien **hace un corazón con los brazos** (manos juntas arriba de la cabeza), el ajolote forma un corazón con sus manitas y suben corazones por la pantalla.
Conteo **anónimo**: no se guardan cuadros, video ni rostros; solo contadores. No se usa reconocimiento facial. Para no contar dos veces a quien sale y regresa, se recuerda por 2 horas una "huella" de su **apariencia** (ropa y silueta: 512 números, solo en memoria, nunca en disco). El video solo se ve con `--debug` y tampoco se graba.

```
Logitech → Jetson Orin Nano (YOLO11n-pose en TensorRT + ByteTrack + apariencia: cuenta visitantes distintos del día, detecta saludos, sirve la pantalla)
                └→ ElevenLabs (voz)   └→ Claude (bienvenidas variadas, opcional)
Laptop/TV → navegador en pantalla completa con la pantalla
```

## Archivos
| Archivo | Qué hace |
|---|---|
| `contador.py` | Programa principal: conteo, saludos, servidor de la pantalla |
| `vision.py` | Cámara + YOLO11n-pose (TensorRT FP16) + ByteTrack (y el conteo por línea, que se usa en la evaluación) |
| `bytetrack_utopia.yaml` | Ajustes de ByteTrack (cuánto aguanta un ID cuando alguien queda tapado) |
| `gestos.py` | Detección del saludo y del corazón (y el rastreador del modo simulación) |
| `voz.py` | Voz de ElevenLabs con caché y frases pregrabadas de respaldo |
| `mensajes.py` | Qué dice la Utopía (Claude opcional + plantillas) |
| `pantalla.html` | La pantalla: papel picado, título UTOPÍA, conteo, corazones, hitos |
| `assets/ajolote3d.js` | Ajolote en 3D (respira, parpadea, mece branquias, mira alrededor, brinca y saluda) |
| `assets/three.module.min.js` | Librería 3D incluida: funciona sin internet |
| `test_gestos.py` | Pruebas de los detectores de saludo y corazón |
| `test_vision.py` | Pruebas del conteo por línea de la evaluación (sin cámara) |
| `reid.py` | Re-identificación por apariencia (OSNet en TensorRT) y memoria de quién salió |
| `test_reid.py` | Pruebas de la memoria de apariencia (sin cámara) |
| `evaluar.py` | Evalúa detección, IDs y conteo con videos anotados de MOTChallenge |
| `evaluar_reid.py` | Evalúa la re-identificación con los mismos videos |
| `modelos/` | `yolo11n-pose-960.engine` (se genera en cada Jetson, no se sube a GitHub) |

## 1. Probar sin Jetson (cualquier compu con Python 3)
```bash
python3 contador.py --sim
```
Abre http://localhost:8080 → tecla **S** = saludo, **C** = corazón, **L** = llegada.

## 2. Voz de ElevenLabs (HOY, con internet)
1. En ElevenLabs elige una voz en español (cálida, amigable) y copia su **Voice ID**.
2. Configura:
   ```bash
   export ELEVENLABS_API_KEY=...
   export ELEVENLABS_VOICE_ID=...
   ```
3. **Pregraba el respaldo** (por si mañana falla el internet):
   ```bash
   python3 voz.py --pregrabar
   ```
   Guarda los audios en `audio_respaldo/`. Escucha alguno para elegir la voz.
4. Prueba una frase: `python3 voz.py "¡Hola! Bienvenida, bienvenido a la UTOPÍA Cuauhtlán."`

Si ElevenLabs no responde, usa el respaldo pregrabado; si tampoco hay, la voz del navegador.

## 3. En la Jetson Orin Nano (JetPack 7.2, CUDA 13, TensorRT 10) con la Logitech

**a) Copiar el proyecto** a la Jetson y revisar la cámara:
```bash
cd ~/utopia-habla
ls /dev/video*                      # debe salir /dev/video0 (la Logitech)
```

**b) Instalar** (una sola vez, con internet). Se usa un entorno que ve el TensorRT de JetPack:
```bash
python3 -m venv --system-site-packages ~/utopia-env
# PyTorch oficial para CUDA 13 (el de pypi.jetson-ai-lab.io/sbsa NO trae la GPU de la Orin, sm_87)
~/utopia-env/bin/pip install --index-url https://download.pytorch.org/whl/cu130 \
    --extra-index-url https://pypi.org/simple torch==2.9.1 torchvision==0.24.1
~/utopia-env/bin/pip install ultralytics onnx onnxslim lap
~/utopia-env/bin/pip install --ignore-installed "numpy>=2,<2.6" "scipy>=1.14"
~/utopia-env/bin/python -c "import torch; print(torch.cuda.is_available())"   # debe decir True
```

**c) Exportar el modelo a TensorRT FP16** (una vez por Jetson, ~12 min; cierren programas pesados):
```bash
mkdir -p modelos && cd modelos
~/utopia-env/bin/yolo export model=yolo11n-pose.pt format=engine half=True imgsz=960 device=0 workspace=2
mv yolo11n-pose.engine yolo11n-pose-960.engine
cd ..
```
El `.engine` depende de cada Jetson (no se sube a GitHub). Opción más ligera: exportar con `imgsz=640`,
renombrar a `yolo11n-pose-640.engine` y correr con `--yolo yolo11n-pose-640.engine --imgsz 640`.

**c2) Re-identificación por apariencia** (opcional pero recomendada; ~11 MB):
```bash
mkdir -p modelos/reid
curl -L -o modelos/reid/osnet_x1_0_msmt17.pt \
  "https://drive.usercontent.google.com/download?id=112EMUfBPYeYg70w-syK6V6Mx8-Qb9Q1M&export=download&confirm=t"
```
La primera vez que corra la convierte sola a TensorRT (~3 min). Sin ese archivo la app funciona igual,
solo que cada entrada cuenta como visitante nuevo.

**d) Correr:**
```bash
export ELEVENLABS_API_KEY=... ELEVENLABS_VOICE_ID=...
~/utopia-env/bin/python contador.py --camara 0
```
Debe decir `Modelo: .../modelos/yolo11n-pose-960.engine` y `Pantalla: http://localhost:8080`.

**e) Revisar el encuadre** con la ventana de debug (cajas con "persona N"; **no se graba nada**). La cámara debe ver a la gente al menos de la cintura para arriba, con las manos, para que funcionen el saludo y el corazón:
`~/utopia-env/bin/python contador.py --camara 0 --debug`

### Cómo cuenta
- La cámara captura a 1280×720 y **YOLO11n-pose** (TensorRT FP16, entrada 960) detecta solo personas, con sus muñecas y hombros para el saludo y el corazón.
- **ByteTrack** (`bytetrack_utopia.yaml`) le da a cada persona un ID que se mantiene mientras camina. Recibe también las detecciones débiles (desde 0.1) para no soltar a quien gira o queda medio tapado.
- La cámara está en un cuarto de una Utopía muy grande, así que no se mide el aforo: se cuentan **personas distintas del día**. La pantalla muestra un solo número, **"Hoy nos han visitado N"**, y se reinicia a medianoche.
- Cada persona nueva suma 1 y recibe la bienvenida (el mismo evento que la tecla **L**). **Quien sale y regresa** en las siguientes 2 horas (`--recordar 120`) no vuelve a contar.
- Se reconoce por **apariencia** (OSNet: ropa y silueta), no por la cara. Cada ID de ByteTrack junta ~15 recortes buenos (~1 s) y se compara con quienes ya se vieron: si se parece ≥ `--parecido` (0.80) y claramente más que al segundo candidato, es la misma persona.
- Se aceptan recortes cortados arriba o abajo (de cerca pasa siempre); solo se descartan los cortados por los lados, los tapados por otra persona y los de baja confianza.
- De cada persona se guardan **varias vistas** (frente, lado, espaldas) para reconocerla aunque regrese en otra postura. También se compara con las pistas que se acaban de perder, porque ByteTrack suele cambiar el ID justo ahí.
- Un ID que dura menos de ~2 s y no se parece a nadie se ignora (suele ser alguien ya contado al que se le cambió el ID).
- Probado en el cuarto: antes contaba 10 veces a la misma persona que entraba y salía 10 veces; con estos cambios, 1 o 2.
- En la consola cada decisión dice con quién se comparó y qué tan parecido salió (`[nueva]`, `[regresó]`, `[ignorado]`), para ajustar `--parecido` con datos del lugar.
- `/estado` da `hoy` (visitantes del día), `regresos` (veces que se reconoció a alguien que volvió) y `ahora` (gente en cuadro, solo para invitar a saludar).
- **Saludo:** una muñeca a la altura del hombro o más arriba que va de lado a lado. Basta con ver un hombro y aguanta cuadros con la mano borrosa. El ajolote responde "¡Hola! Me alegra verte por aquí."
- Velocidad medida en la Orin Nano: modelo + ByteTrack ≈ **41 ms por cuadro** (960) o 26 ms (640); la apariencia agrega ~10 ms. La app va a 15 fps (lo que da la cámara). La C920 entrega 15 fps con poca luz; para forzar 30 fps (imagen más oscura): `v4l2-ctl -d /dev/video0 -c exposure_dynamic_framerate=0`.

### Qué tan bien sigue a la gente (evaluación con videos reales)
Se probó con videos anotados a mano de **MOTChallenge** (calles, plazas y una estación con multitud: MOT16 y MOT20),
con cámara fija, a 15 fps como la C920, y solo con la gente a menos de ~6 m (≥20 % del alto de la imagen).
Para medir el seguimiento se contaron cruces de 5 líneas virtuales por video (330 cruces reales en total); es la versión anterior del conteo y sigue disponible en `evaluar.py`.

| Versión | Error de conteo | Cruces que faltan | Cruces que sobran | IDF1 |
|---|---|---|---|---|
| Primera versión (416, ByteTrack sin ajustar) | 65.2 % | 209 | 6 | 42.5 % |
| 640 + ByteTrack ajustado | 26.7 % | 76 | 12 | 69.0 % |
| **960 + ByteTrack ajustado (la que corre)** | **19.4 %** | **48** | **16** | **75.9 %** |

- **Casi no cuenta doble:** los cruces que sobran son ~5 % (16 de 330). Casi todo el error son cruces que *faltan*.
- **Calle con poca gente:** casi exacto (MOT16-09: 43 vs 41 reales; MOT16-04: 16 vs 20).
- **Multitud tipo metro (MOT20-02):** detecta al 83 % de la gente y cuenta 191 de 223 cruces. Los que faltan son personas tapadas por otras, así que en multitudes muy densas el conteo queda **un poco por debajo** del real.
- Lo que no ayudó (y por eso no está): `yolo11s-pose` (3× más lento y peor en multitud) y re-vincular IDs por posición (juntaba a personas distintas).

**Re-identificación por apariencia** (`evaluar_reid.py`, mismos videos): de las veces que dijo "es alguien que volvió",
acertó el **90 %** (9 de 10), y reconoció al **39 %** de quienes regresaban con otro ID. Está ajustada para ser
conservadora: confundir a dos personas (dejar de contar a alguien) es peor que no reconocer a quien volvió.
Funciona mejor con ropa variada y gente cerca; con multitudes de abrigos oscuros parecidos casi no se arriesga.
Por eso el total del día puede quedar **un poco arriba** del real: quien regresa y no se reconoce cuenta otra vez. (Después se bajó el umbral a 0.80 con datos del cuarto real, donde una misma persona dio 0.77-0.90 y dos distintas ~0.5.)
Los videos de prueba son cortos (20-90 s), así que hay pocos casos de regreso: tómenlo como referencia, no como garantía.

Para repetir la evaluación (descarga ~7 GB):
```bash
mkdir -p ~/datasets-mot && cd ~/datasets-mot
curl -LO https://motchallenge.net/data/MOT16.zip && unzip -q MOT16.zip -d MOT16
curl -LO https://motchallenge.net/data/MOT20.zip && unzip -q MOT20.zip
cd ~/utopia-habla && D=~/datasets-mot
~/utopia-env/bin/python evaluar.py $D/MOT16/train/MOT16-{02,04,09} $D/MOT20/train/MOT20-0{1,2} \
    --modelo modelos/yolo11n-pose-960.engine --imgsz 960 --alto-min 0.2
```

## Arranque automático al prender la Jetson
```bash
~/Downloads/utopia-habla/servicio/instalar.sh
```
- Instala `utopia.service` como servicio de usuario (sin sudo): arranca al prender la Jetson aunque nadie inicie sesión, y si se cae se reinicia solo en 5 s. Usa el puerto **8091** (en esta Jetson el 8080 ya lo ocupa otro programa).
- Al iniciar sesión en el escritorio se abre la pantalla en Firefox a pantalla completa (`servicio/abrir_pantalla.sh`). Para salir: **Alt+F4**.
- Para que la sesión entre sola sin pedir contraseña, activen el inicio de sesión automático (Configuración → Usuarios → Inicio de sesión automático).
- Claves opcionales en `~/.config/utopia.env` (una por línea, `ELEVENLABS_API_KEY=...`).
- Ver estado: `systemctl --user status utopia` · registro: `journalctl --user -u utopia -f` · detener: `systemctl --user stop utopia` · quitar: `systemctl --user disable --now utopia`.

## 4. La pantalla
- En la Jetson: `hostname -I` para ver su IP. Desde la laptop (misma red, o cable USB → normalmente 192.168.55.1): **http://IP-DE-LA-JETSON:8080**
- **F11** para pantalla completa y clic en **"Activar voz"** (el navegador exige un clic).
- **Logos oficiales:** si SEDECO los manda, guárdalos como `assets/logos.png` y aparecen solos arriba a la izquierda.
- El ajolote es una ilustración propia en 3D (no es un personaje oficial). Si la compu no soporta 3D, aparece solo un dibujo plano de respaldo.
- **Abran la pantalla en la laptop**, no en el navegador de la Jetson: el 3D se ve más fluido y la Jetson queda libre para la cámara.

## Opciones
| Opción | Para qué |
|---|---|
| `--hitos 50,100,250,500,1000` | Celebraciones "¡Persona número X!" |
| `--intervalo 7` | Segundos mínimos entre bienvenidas |
| `--invitar 40` | Si hay gente y nada pasa en 40 s, invita a saludar (0 = nunca) |
| `--umbral 0.35` | Confianza mínima para detectar a una persona |
| `--imgsz 960` | Tamaño de imagen para YOLO (debe coincidir con el del `.engine` exportado) |
| `--motor jetson` | Usar jetson-inference en vez de YOLO (solo si ya lo tienen instalado) |
| `--ancho 1280 --alto 720` | Resolución de captura de la cámara |
| `--debug` (o `--ver`) | Ventana con cajas y "persona N" (no se graba) |
| `--sim` | Sin cámara: gente simulada; tecla L = llegada |
| `--recordar 120` | Minutos que se recuerda la apariencia de quien salió (más alto = menos dobles, pero más riesgo de confundir a dos personas parecidas) |
| `--parecido 0.80` | Parecido mínimo (0-1) para decir que es la misma persona; súbanlo si junta a gente distinta, bájenlo si cuenta doble |
| `--reid no` | Apagar la re-identificación por apariencia |
| `--yolo archivo` | Otro modelo (`.engine` o `.pt`; se busca también en `modelos/`). Si falta el `.engine`, usa el `.pt` (más lento) |
| `UTOPIA_NOMBRE="la UTOPÍA Cuauhtlán"` | Nombre que se dice y se muestra |
| `ANTHROPIC_API_KEY=...` | Opcional: Claude escribe bienvenidas más variadas |

## Respaldo en vivo
- Tecla **S**: el ajolote saluda. Tecla **C**: el ajolote hace corazón. Tecla **L**: simula una llegada.
- Si la cámara falla: `python3 contador.py --sim` y la pantalla sigue viva.

## Tips de montaje
- Cámara arriba o abajo de la pantalla, a la altura del pecho, mirando a la gente que ve la pantalla.
- Que se vea el cuerpo de la cintura para arriba **y espacio arriba de la cabeza** (para detectar saludos y corazones).
- El corazón que se detecta es con los **brazos** (manos juntas sobre la cabeza); el de dedos es muy pequeño para la cámara a distancia.
- Evitar contraluz; probar con la luz real del lugar.
