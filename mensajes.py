"""Textos que dice la Utopía. Claude (opcional) para variar bienvenidas; plantillas siempre de respaldo.
Python 3.6, solo librería estándar."""
import json
import os
import random
import urllib.request

MODELO = os.environ.get("CLAUDE_MODEL", "claude-haiku-5-5")
LUGAR = os.environ.get("UTOPIA_NOMBRE", "la UTOPÍA Cuauhtlán")


def _franja(hora):
    return "Buenos días" if hora < 12 else ("Buenas tardes" if hora < 19 else "Buenas noches")


def _personas(n):
    return "1 persona" if n == 1 else "{} personas".format(n)


def saludo(ctx):
    return random.choice([
        "¡Hola, hola! ¡Qué bonito saludo!",
        "¡Hola! Yo también te saludo. ¡Bienvenida, bienvenido!",
        "¡Ese saludo me encantó! Ya somos {} aquí.".format(ctx["ahora"]),
        "¡Hola! Gracias por saludarme. ¡Disfruta tu Utopía!",
        "¡Hola, hola! ¡Qué gusto verte por aquí!",
    ])


def corazon(ctx):
    return random.choice([
        "¡Un corazón para ti también! Gracias por venir.",
        "¡Ese corazón está precioso! La Utopía también te quiere.",
    ])


def plantilla(evento, ctx):
    s = _franja(ctx["hora"])
    if evento["tipo"] == "hito":
        return random.choice([
            "¡{n} personas ya conocen {l}! Gracias por estrenarla con nosotros.",
            "¡Lo logramos! Hoy ya vinimos {n} personas a estrenar {l}.",
        ]).format(n=evento["n"], l=LUGAR)
    k = evento.get("llegan", 1)
    if k > 1:
        return random.choice([
            "¡{s}! Bienvenidos a los {k} que acaban de llegar. Ahora somos {a} aquí.",
            "¡Qué gusto verlos! Llegaron {k} más: ya somos {a} en {l}.",
        ]).format(s=s, k=k, a=ctx["ahora"], l=LUGAR)
    return random.choice([
        "¡{s}, bienvenida, bienvenido a {l}! Ahora somos {a} aquí.",
        "¡Hola! Qué bueno que viniste. Contigo ya somos {a}.",
        "¡{s}! Pásale, estás en tu casa. Hoy ya nos visitaron {h}.",
    ]).format(s=s, l=LUGAR, a=ctx["ahora"], h=_personas(ctx["hoy"]))


def con_claude(evento, ctx, timeout=5):
    key = os.environ.get("ANTHROPIC_API_KEY")
    if not key or evento["tipo"] in ("saludo", "corazon"):
        return None
    if evento["tipo"] == "hito":
        que = "Se alcanzó un hito: la persona número {} en conocer esta Utopía, que hoy se inaugura. Celébralo.".format(evento["n"])
    elif evento.get("llegan", 1) > 1:
        que = "Acaban de llegar {} personas juntas. Dales la bienvenida.".format(evento["llegan"])
    else:
        que = "Acaba de llegar una persona. Dale la bienvenida."
    prompt = (
        "Eres la voz de {l}, un espacio público comunitario de la Ciudad de México que hoy se inaugura. "
        "Hablas en una pantalla y en voz alta. Son las {hh}:{mm}. Personas aquí ahora: {a}. Visitas hoy: {h}.\n{q}\n"
        "Reglas: una o dos frases cortas (máx. 25 palabras), cálido, mexicano, para todas las edades; "
        "no describas a nadie (solo cuentas personas, no las ves); no inventes servicios ni horarios; "
        "no menciones partidos ni personas públicas; sin emojis. Responde solo con el mensaje."
    ).format(l=LUGAR, hh=ctx["hora"], mm="%02d" % ctx["minuto"], a=ctx["ahora"], h=ctx["hoy"], q=que)
    body = json.dumps({"model": MODELO, "max_tokens": 100,
                       "messages": [{"role": "user", "content": prompt}]}).encode()
    req = urllib.request.Request("https://api.anthropic.com/v1/messages", data=body, headers={
        "x-api-key": key, "anthropic-version": "2023-06-01", "content-type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            txt = json.loads(r.read().decode())["content"][0]["text"].strip().strip('"')
        return txt or None
    except Exception as e:
        print("[mensajes] Claude no disponible:", e)
        return None


def generar(evento, ctx):
    if evento["tipo"] == "saludo":
        return saludo(ctx)
    if evento["tipo"] == "corazon":
        return corazon(ctx)
    return con_claude(evento, ctx) or plantilla(evento, ctx)
