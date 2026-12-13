"""Voz con ElevenLabs + caché en disco + frases pregrabadas de respaldo (Python 3.6).

Variables de entorno:
  ELEVENLABS_API_KEY   (obligatoria para voz ElevenLabs)
  ELEVENLABS_VOICE_ID  (id de la voz elegida en ElevenLabs)
  ELEVENLABS_MODEL     (default: eleven_multilingual_v2)

Pregrabar respaldo (hacerlo HOY con internet):
  python3 voz.py --pregrabar
"""
import glob
import hashlib
import json
import os
import random
import urllib.request

AQUI = os.path.dirname(os.path.abspath(__file__))
CACHE = os.path.join(AQUI, "audio_cache")
RESPALDO = os.path.join(AQUI, "audio_respaldo")
LUGAR = os.environ.get("UTOPIA_NOMBRE", "la UTOPÍA Cuauhtlán")

# Frases SIN números: sirven aunque no haya internet
FRASES_RESPALDO = {
    "saludo": [
        "¡Hola, hola! ¡Qué bonito saludo!",
        "¡Hola! Yo también te saludo. ¡Bienvenida, bienvenido!",
        "¡Ese saludo me encantó! ¡Qué gusto verte por aquí!",
        "¡Hola! Gracias por saludarme. ¡Disfruta tu Utopía!",
    ],
    "corazon": [
        "¡Un corazón para ti también! Gracias por venir.",
        "¡Ese corazón está precioso! La Utopía también te quiere.",
    ],
    "bienvenida": [
        "¡Bienvenidas y bienvenidos a " + LUGAR + "! Esta es su casa.",
        "¡Qué gusto que vinieron! Pásenle, la Utopía es de todas y de todos.",
        "¡Hola! Bienvenida, bienvenido. ¡Hoy estrenamos Utopía!",
    ],
    "hito": [
        "¡Lo logramos! ¡Gracias por llenar de vida esta Utopía!",
        "¡Qué emoción! ¡Ya somos muchísimas personas estrenando esta Utopía!",
    ],
    "invitacion": [
        "¡Saluda a la Utopía! Levanta tu mano y salúdame.",
        "¿Me haces un corazón? ¡Junta tus manos arriba de tu cabeza!",
        "¿Me saludas? ¡Mueve tu mano!",
    ],
}


def _clave(texto):
    return hashlib.sha1(texto.encode("utf-8")).hexdigest()[:16]


def _elevenlabs(texto, timeout=8):
    key = os.environ.get("ELEVENLABS_API_KEY")
    voz = os.environ.get("ELEVENLABS_VOICE_ID")
    if not key or not voz:
        return None
    body = json.dumps({
        "text": texto,
        "model_id": os.environ.get("ELEVENLABS_MODEL", "eleven_multilingual_v2"),
        "voice_settings": {"stability": 0.45, "similarity_boost": 0.8, "style": 0.35},
    }).encode()
    req = urllib.request.Request(
        "https://api.elevenlabs.io/v1/text-to-speech/{}".format(voz), data=body,
        headers={"xi-api-key": key, "content-type": "application/json", "accept": "audio/mpeg"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.read()
    except Exception as e:
        print("[voz] ElevenLabs no disponible:", e)
        return None


def audio(texto, categoria=None):
    """Devuelve bytes mp3: caché → ElevenLabs → respaldo pregrabado de la categoría → None."""
    os.makedirs(CACHE, exist_ok=True)
    ruta = os.path.join(CACHE, _clave(texto) + ".mp3")
    if os.path.exists(ruta):
        with open(ruta, "rb") as f:
            return f.read()
    datos = _elevenlabs(texto)
    if datos:
        with open(ruta, "wb") as f:
            f.write(datos)
        return datos
    if categoria:
        opciones = glob.glob(os.path.join(RESPALDO, categoria, "*.mp3"))
        if opciones:
            with open(random.choice(opciones), "rb") as f:
                return f.read()
    return None


def pregrabar():
    total = 0
    for cat, frases in FRASES_RESPALDO.items():
        carpeta = os.path.join(RESPALDO, cat)
        os.makedirs(carpeta, exist_ok=True)
        for i, t in enumerate(frases):
            datos = _elevenlabs(t)
            if not datos:
                print("✗ no se pudo:", t)
                continue
            with open(os.path.join(carpeta, "{:02d}.mp3".format(i)), "wb") as f:
                f.write(datos)
            # también al caché para que el texto exacto salga instantáneo
            os.makedirs(CACHE, exist_ok=True)
            with open(os.path.join(CACHE, _clave(t) + ".mp3"), "wb") as f:
                f.write(datos)
            total += 1
            print("✓", cat, "·", t)
    print("Listo: {} audios de respaldo en {}".format(total, RESPALDO))


if __name__ == "__main__":
    import sys
    if "--pregrabar" in sys.argv:
        pregrabar()
    else:
        t = " ".join(a for a in sys.argv[1:]) or "¡Hola! Bienvenida, bienvenido a " + LUGAR + "."
        d = audio(t)
        print("ok, {} bytes".format(len(d)) if d else "sin audio (revisa ELEVENLABS_API_KEY y ELEVENLABS_VOICE_ID)")
