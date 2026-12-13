# La Utopía que te habla — UTOPÍA Cuauhtlán

Pantalla interactiva para la inauguración: cuenta cuántas personas hay y les da la bienvenida con voz. Si alguien **saluda con la mano**, el ajolote le regresa el saludo; si alguien **hace un corazón con los brazos** (manos juntas arriba de la cabeza), el ajolote forma un corazón con sus manitas y suben corazones por la pantalla.
Conteo **anónimo**: no se guarda video ni se reconocen rostros, solo números.

```
Logitech → Jetson Nano (detecta personas y su postura, cuenta, detecta saludos, sirve la pantalla)
                └→ ElevenLabs (voz)   └→ Claude (bienvenidas variadas, opcional)
Laptop/TV → navegador en pantalla completa con la pantalla
```

## Archivos
| Archivo | Qué hace |
|---|---|
| `contador.py` | Programa principal: cámara, conteo, saludos, servidor de la pantalla |
| `gestos.py` | Seguimiento de personas y detección del saludo |
| `voz.py` | Voz de ElevenLabs con caché y frases pregrabadas de respaldo |
| `mensajes.py` | Qué dice la Utopía (Claude opcional + plantillas) |
| `pantalla.html` | La pantalla: papel picado, título UTOPÍA, conteo, corazones, hitos |
| `assets/ajolote3d.js` | Ajolote en 3D (respira, parpadea, mece branquias, mira alrededor, brinca y saluda) |
| `assets/three.module.min.js` | Librería 3D incluida: funciona sin internet |
| `test_gestos.py` | Pruebas de los detectores de saludo y corazón |

## 1. Probar sin Jetson (cualquier compu con Python 3)
```bash
python3 contador.py --simular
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

## 3. En la Jetson Orin Nano (Ubuntu 24.04) con la Logitech

**a) Copiar el proyecto** a la Jetson (USB o `scp`) y entrar a la carpeta:
```bash
cd ~/utopia-habla
ls /dev/video*                      # debe salir /dev/video0 (la Logitech)
```

**b) Instalar** (en Ubuntu 24.04 se usa un entorno virtual):
```bash
sudo apt install -y python3-venv python3-pip
python3 -m venv ~/utopia-env
source ~/utopia-env/bin/activate
pip install ultralytics
```
La primera vez que corra descarga el modelo `yolo11n-pose.pt` (6 MB): **háganlo hoy con internet**.

**c) Correr:**
```bash
source ~/utopia-env/bin/activate
export ELEVENLABS_API_KEY=... ELEVENLABS_VOICE_ID=...
python3 contador.py --camara 0
```
Debe decir `Pantalla: http://localhost:8080`.

**d) Ver lo que detecta** (solo si la Jetson tiene escritorio): `python3 contador.py --camara 0 --ver`

**Si va lento:** bajen `--imgsz 320`. Para usar la GPU hace falta el PyTorch de NVIDIA para su JetPack; con la CPU de la Orin normalmente alcanza para esta demo.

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
| `--imgsz 416` | Tamaño de imagen para YOLO (320 = más rápido) |
| `--motor jetson` | Usar jetson-inference en vez de YOLO (solo si ya lo tienen instalado) |
| `--modo linea --linea 0.5` | Contar entradas cruzando una línea (en una puerta) |
| `UTOPIA_NOMBRE="la UTOPÍA Cuauhtlán"` | Nombre que se dice y se muestra |
| `ANTHROPIC_API_KEY=...` | Opcional: Claude escribe bienvenidas más variadas |

## Respaldo en vivo
- Tecla **S**: el ajolote saluda. Tecla **C**: el ajolote hace corazón. Tecla **L**: simula una llegada.
- Si la cámara falla: `python3 contador.py --simular` y la pantalla sigue viva.

## Tips de montaje
- Cámara arriba o abajo de la pantalla, a la altura del pecho, mirando a la gente que ve la pantalla.
- Que se vea el cuerpo de la cintura para arriba **y espacio arriba de la cabeza** (para detectar saludos y corazones).
- El corazón que se detecta es con los **brazos** (manos juntas sobre la cabeza); el de dedos es muy pequeño para la cámara a distancia.
- Evitar contraluz; probar con la luz real del lugar.
