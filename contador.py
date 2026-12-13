#!/usr/bin/env python3
"""La Utopía que te habla — conteo anónimo, saludo con la mano y servidor de la pantalla.
Compatible con Python 3.6 (Jetson Nano, JetPack 4.x).

    python3 contador.py --camara /dev/video0     # Jetson + Logitech (requiere jetson-inference)
    python3 contador.py --simular                # sin cámara, para probar la pantalla

Pantalla:  http://localhost:8080   ·   desde la laptop por USB: http://192.168.55.1:8080

Privacidad: no se guarda video ni imágenes; solo números.
"""
import argparse
import datetime
import json
import os
import random
import socketserver
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from urllib.parse import urlparse, parse_qs

import mensajes
import voz
from gestos import Rastreador, DetectorSaludo, DetectorCorazon

AQUI = os.path.dirname(os.path.abspath(__file__))


class Estado(object):
    def __init__(self, hitos):
        self.lock = threading.Lock()
        self.ahora = self.hoy = self.entradas = self.salidas = 0
        self.fps = 0.0
        self.camara_ok = False
        self.evento = None
        self.evento_id = 0
        self.hitos = sorted(hitos)
        self.hitos_hechos = set()
        self.dia = datetime.date.today()
        self.pendientes = 0
        self.saludos_pend = 0
        self.corazones_pend = 0
        self.ultimo_msg = 0.0
        self.ultima_actividad = time.time()

    def snapshot(self):
        with self.lock:
            return {"ahora": self.ahora, "hoy": self.hoy, "entradas": self.entradas,
                    "salidas": self.salidas, "fps": round(self.fps, 1), "camara_ok": self.camara_ok,
                    "evento": self.evento, "hora": time.strftime("%H:%M"), "lugar": mensajes.LUGAR}

    def nuevo_dia(self):
        hoy = datetime.date.today()
        if hoy != self.dia:
            self.dia, self.hoy, self.entradas, self.salidas = hoy, 0, 0, 0
            self.hitos_hechos = set()


ESTADO = None


def publicar(tipo, texto, n=None):
    with ESTADO.lock:
        ESTADO.evento_id += 1
        ESTADO.evento = {"id": ESTADO.evento_id, "tipo": tipo, "texto": texto, "n": n, "ts": time.time()}
        ESTADO.ultima_actividad = time.time()
    print("[{}] {}".format(tipo, texto))
    # pre-calienta el audio para que la pantalla lo reciba sin esperar
    threading.Thread(target=voz.audio, args=(texto, tipo), daemon=True).start()


def hilo_mensajes(args):
    """Prioridad: saludo > hito > bienvenida > invitación. Un mensaje a la vez, sin saturar."""
    while True:
        time.sleep(0.2)
        with ESTADO.lock:
            ESTADO.nuevo_dia()
            ahora_t = datetime.datetime.now()
            ctx = {"ahora": ESTADO.ahora, "hoy": ESTADO.hoy, "hora": ahora_t.hour, "minuto": ahora_t.minute}
            libre = time.time() - ESTADO.ultimo_msg >= args.intervalo
            accion = None
            if ESTADO.corazones_pend and time.time() - ESTADO.ultimo_msg >= 2.5:
                accion, n = "corazon", ESTADO.corazones_pend
                ESTADO.corazones_pend = 0
                ESTADO.saludos_pend = 0
            elif ESTADO.saludos_pend and time.time() - ESTADO.ultimo_msg >= 2.5:
                accion, n = "saludo", ESTADO.saludos_pend
                ESTADO.saludos_pend = 0
            else:
                for h in ESTADO.hitos:
                    if ESTADO.hoy >= h and h not in ESTADO.hitos_hechos:
                        ESTADO.hitos_hechos.add(h)
                        accion, n = "hito", h
                if not accion and libre and ESTADO.pendientes:
                    accion, n = "bienvenida", ESTADO.pendientes
                    ESTADO.pendientes = 0
                elif (not accion and ESTADO.ahora > 0 and args.invitar > 0
                      and time.time() - ESTADO.ultima_actividad > args.invitar):
                    accion, n = "invitacion", None
            if accion:
                ESTADO.ultimo_msg = time.time()
        if accion == "corazon":
            publicar("corazon", mensajes.generar({"tipo": "corazon"}, ctx), n)
        elif accion == "saludo":
            publicar("saludo", mensajes.generar({"tipo": "saludo"}, ctx), n)
        elif accion == "hito":
            publicar("hito", mensajes.generar({"tipo": "hito", "n": n}, ctx), n)
        elif accion == "bienvenida":
            publicar("bienvenida", mensajes.generar({"tipo": "bienvenida", "llegan": n}, ctx), n)
        elif accion == "invitacion":
            publicar("invitacion", random.choice(voz.FRASES_RESPALDO["invitacion"]))


def registrar_llegadas(k):
    if k > 0:
        with ESTADO.lock:
            ESTADO.hoy += k
            ESTADO.pendientes += k


def registrar_corazon():
    with ESTADO.lock:
        ESTADO.corazones_pend += 1


def registrar_saludo():
    with ESTADO.lock:
        ESTADO.saludos_pend += 1


DET_CORAZON = DetectorCorazon()


def procesar(rast, det, personas, args):
    """personas: dicts {"c": (x,y), "brazos": [(muneca, hombro, ancho)], "kp": {nombre: (x,y)}} normalizados."""
    nuevos, ids = rast.actualizar([p["c"] for p in personas])
    for pid, p in zip(ids, personas):
        if p.get("kp") and DET_CORAZON.actualizar(pid, p["kp"]):
            registrar_corazon()
            continue                     # un corazón no cuenta también como saludo
        if p["brazos"] and det.actualizar(pid, p["brazos"]):
            registrar_saludo()
    det.limpiar(list(rast.objs))
    DET_CORAZON.limpiar(list(rast.objs))
    if args.modo == "cuadro":
        registrar_llegadas(nuevos)
        with ESTADO.lock:
            ESTADO.ahora = rast.visibles()
            ESTADO.entradas = ESTADO.hoy
    else:
        cin = cout = 0
        for o in rast.objs.values():
            lado = 1 if o["c"][0] > args.linea else -1
            if o["lado"] is not None and lado != o["lado"] and o["perdido"] == 0:
                if lado == args.sentido:
                    cin += 1
                else:
                    cout += 1
            o["lado"] = lado
        registrar_llegadas(cin)
        with ESTADO.lock:
            ESTADO.entradas += cin
            ESTADO.salidas += cout
            ESTADO.ahora = max(0, args.inicial + ESTADO.entradas - ESTADO.salidas)


# ------------------------------------------------------------------ cámara real
def bucle_camara(args):
    try:
        import jetson.inference as ji
        import jetson.utils as ju
    except ImportError:
        try:
            import jetson_inference as ji
            import jetson_utils as ju
        except ImportError:
            print("No encontré jetson-inference. Instálalo o usa --simular.")
            os._exit(1)
    red = ji.poseNet(args.modelo, threshold=args.umbral)
    fuente = ju.videoSource(args.camara, argv=["--input-width={}".format(args.ancho),
                                               "--input-height={}".format(args.alto)])
    vista = ju.videoOutput("display://0") if args.ver else None
    rast, det = Rastreador(), DetectorSaludo()
    with ESTADO.lock:
        ESTADO.camara_ok = True
    t_prev = time.time()
    while True:
        img = fuente.Capture()
        if img is None:
            continue
        poses = red.Process(img, overlay="links,keypoints" if vista else "none")
        w, h = float(img.width), float(img.height)
        personas = []
        for pose in poses:
            kp = {}
            for nombre in ("neck", "left_shoulder", "right_shoulder", "left_wrist", "right_wrist", "nose"):
                i = pose.FindKeypoint(nombre)
                if i >= 0:
                    k = pose.Keypoints[i]
                    kp[nombre] = (k.x / w, k.y / h)
            if not kp:
                continue
            c = kp.get("neck") or kp.get("nose") or list(kp.values())[0]
            brazos = []
            if "left_shoulder" in kp and "right_shoulder" in kp:
                ancho = abs(kp["left_shoulder"][0] - kp["right_shoulder"][0])
                for lado in ("left", "right"):
                    if lado + "_wrist" in kp:
                        brazos.append((kp[lado + "_wrist"], kp[lado + "_shoulder"], ancho))
            personas.append({"c": c, "brazos": brazos, "kp": kp})
        procesar(rast, det, personas, args)
        if vista:
            vista.Render(img)
            vista.SetStatus("Personas: {}".format(rast.visibles()))
        dt, t_prev = time.time() - t_prev, time.time()
        with ESTADO.lock:
            ESTADO.fps = 0.9 * ESTADO.fps + 0.1 * (1.0 / dt if dt > 0 else 0)
        if not fuente.IsStreaming():
            break


# ------------------------------------------------------------- cámara con YOLO
def bucle_yolo(args):
    """Detección de postura con Ultralytics YOLO (funciona en Orin Nano con JetPack reciente)."""
    try:
        import cv2
        from ultralytics import YOLO
    except ImportError:
        print("Falta instalar: pip install ultralytics   (ver README)")
        os._exit(1)
    modelo = YOLO(args.yolo)
    cam = int(args.camara) if str(args.camara).isdigit() else args.camara
    cap = cv2.VideoCapture(cam, cv2.CAP_V4L2) if isinstance(cam, int) else cv2.VideoCapture(cam)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.ancho)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.alto)
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    if not cap.isOpened():
        print("No pude abrir la cámara", args.camara)
        os._exit(1)
    # índices COCO de los puntos del cuerpo
    NOM = {"nose": 0, "left_shoulder": 5, "right_shoulder": 6, "left_wrist": 9, "right_wrist": 10}
    rast, det = Rastreador(), DetectorSaludo()
    with ESTADO.lock:
        ESTADO.camara_ok = True
    t_prev = time.time()
    while True:
        ok, frame = cap.read()
        if not ok:
            with ESTADO.lock:
                ESTADO.camara_ok = False
            time.sleep(0.2)
            continue
        with ESTADO.lock:
            ESTADO.camara_ok = True
        res = modelo.predict(frame, imgsz=args.imgsz, conf=args.umbral, classes=[0], verbose=False,
                             device=args.dispositivo)[0]
        personas = []
        if res.keypoints is not None and len(res.keypoints):
            xyn = res.keypoints.xyn.cpu().numpy()
            cf = res.keypoints.conf.cpu().numpy() if res.keypoints.conf is not None else None
            for i in range(len(xyn)):
                kp = {}
                for nombre, j in NOM.items():
                    x, y = float(xyn[i][j][0]), float(xyn[i][j][1])
                    visible = (cf is None or cf[i][j] > 0.4) and (x > 0 or y > 0)
                    if visible:
                        kp[nombre] = (x, y)
                if not kp:
                    continue
                if "left_shoulder" in kp and "right_shoulder" in kp:
                    c = ((kp["left_shoulder"][0] + kp["right_shoulder"][0]) / 2, (kp["left_shoulder"][1] + kp["right_shoulder"][1]) / 2)
                else:
                    c = kp.get("nose") or list(kp.values())[0]
                brazos = []
                if "left_shoulder" in kp and "right_shoulder" in kp:
                    ancho = abs(kp["left_shoulder"][0] - kp["right_shoulder"][0])
                    for lado in ("left", "right"):
                        if lado + "_wrist" in kp:
                            brazos.append((kp[lado + "_wrist"], kp[lado + "_shoulder"], ancho))
                personas.append({"c": c, "brazos": brazos, "kp": kp})
        procesar(rast, det, personas, args)
        if args.ver:
            cv2.imshow("Utopia - deteccion", res.plot())
            cv2.waitKey(1)
        dt, t_prev = time.time() - t_prev, time.time()
        with ESTADO.lock:
            ESTADO.fps = 0.9 * ESTADO.fps + 0.1 * (1.0 / dt if dt > 0 else 0)


# ------------------------------------------------------------------ simulación
def bucle_simulado(args):
    rast, det = Rastreador(min_visto=2), DetectorSaludo()
    gente = []
    with ESTADO.lock:
        ESTADO.camara_ok = True
    t0 = time.time()
    while True:
        t = time.time() - t0
        if random.random() < 0.03 and len(gente) < 8:
            gente.append({"x": random.random(), "vx": random.uniform(-0.006, 0.006),
                          "vida": random.randint(60, 260), "saluda": random.random() < 0.2,
                          "corazon": random.random() < 0.12})
        personas = []
        for p in gente:
            p["x"] += p["vx"]
            p["vida"] -= 1
            ho = (p["x"], 0.5)
            mu = (p["x"] + 0.06 * __import__("math").sin(t * 15), 0.35) if p["saluda"] else (p["x"], 0.8)
            kp = {}
            if p["corazon"]:
                kp = {"left_shoulder": (p["x"] + 0.06, 0.5), "right_shoulder": (p["x"] - 0.06, 0.5),
                      "left_wrist": (p["x"] + 0.01, 0.3), "right_wrist": (p["x"] - 0.01, 0.3)}
                mu = (p["x"], 0.8)
            personas.append({"c": (p["x"], 0.4), "brazos": [(mu, ho, 0.12)], "kp": kp})
        gente = [p for p in gente if p["vida"] > 0 and 0 <= p["x"] <= 1]
        procesar(rast, det, personas, args)
        with ESTADO.lock:
            ESTADO.fps = 15.0
        time.sleep(1 / 15.0)


# ------------------------------------------------------------------ servidor
class Manejador(BaseHTTPRequestHandler):
    def do_GET(self):
        u = urlparse(self.path)
        if u.path == "/estado":
            self._ok("application/json; charset=utf-8", json.dumps(ESTADO.snapshot(), ensure_ascii=False).encode())
        elif u.path == "/voz":
            q = parse_qs(u.query)
            texto = (q.get("t") or [""])[0][:400]
            datos = voz.audio(texto, (q.get("c") or [None])[0]) if texto else None
            if datos:
                self._ok("audio/mpeg", datos)
            else:
                self._ok("text/plain", b"", 204)      # la pantalla usa la voz del navegador
        elif u.path in ("/", "/index.html"):
            with open(os.path.join(AQUI, "pantalla.html"), "rb") as f:
                self._ok("text/html; charset=utf-8", f.read())
        elif u.path.startswith("/assets/"):
            ruta = os.path.normpath(os.path.join(AQUI, u.path.lstrip("/")))
            if ruta.startswith(os.path.join(AQUI, "assets")) and os.path.isfile(ruta):
                tipo = {"png": "image/png", "svg": "image/svg+xml", "jpg": "image/jpeg", "js": "text/javascript; charset=utf-8", "mp3": "audio/mpeg"}.get(ruta.rsplit(".", 1)[-1], "application/octet-stream")
                with open(ruta, "rb") as f:
                    self._ok(tipo, f.read())
            else:
                self._ok("text/plain", b"no", 404)
        else:
            self._ok("text/plain", b"no", 404)

    def do_POST(self):
        if self.path.startswith("/llegada"):
            registrar_llegadas(1)
        elif self.path.startswith("/saludo"):
            registrar_saludo()
        elif self.path.startswith("/corazon"):
            registrar_corazon()
        else:
            return self._ok("text/plain", b"no", 404)
        self._ok("text/plain", b"ok")

    def _ok(self, tipo, datos, code=200):
        self.send_response(code)
        self.send_header("Content-Type", tipo)
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        if datos:
            self.wfile.write(datos)

    def log_message(self, *a):
        pass


class Servidor(socketserver.ThreadingMixIn, HTTPServer):
    daemon_threads = True


def main():
    global ESTADO
    ap = argparse.ArgumentParser(description="La Utopía que te habla")
    ap.add_argument("--simular", action="store_true")
    ap.add_argument("--camara", default="0", help="índice (0) o ruta de la cámara")
    ap.add_argument("--motor", choices=["yolo", "jetson"], default="yolo",
                    help="yolo: Ultralytics (recomendado en Orin Nano) · jetson: jetson-inference")
    ap.add_argument("--yolo", default="yolo11n-pose.pt", help="modelo YOLO de postura (.pt o .engine)")
    ap.add_argument("--imgsz", type=int, default=416)
    ap.add_argument("--dispositivo", default=None, help="0 = GPU, cpu = CPU (por defecto: automático)")
    ap.add_argument("--ancho", type=int, default=640)
    ap.add_argument("--alto", type=int, default=480)
    ap.add_argument("--modelo", default="resnet18-body")
    ap.add_argument("--umbral", type=float, default=0.35)
    ap.add_argument("--modo", choices=["cuadro", "linea"], default="cuadro")
    ap.add_argument("--linea", type=float, default=0.5)
    ap.add_argument("--sentido", type=int, choices=[1, -1], default=1)
    ap.add_argument("--inicial", type=int, default=0)
    ap.add_argument("--hitos", default="50,100,250,500,1000,2000,5000")
    ap.add_argument("--intervalo", type=float, default=7.0, help="segundos mínimos entre bienvenidas")
    ap.add_argument("--invitar", type=float, default=40.0, help="si hay gente y nada pasa en N s, invita a saludar (0 = nunca)")
    ap.add_argument("--puerto", type=int, default=8080)
    ap.add_argument("--ver", action="store_true", help="ventana con el esqueleto detectado (pruebas)")
    args = ap.parse_args()

    ESTADO = Estado([int(x) for x in args.hitos.split(",") if x.strip()])
    threading.Thread(target=hilo_mensajes, args=(args,), daemon=True).start()
    if args.simular:
        fuente = bucle_simulado
    else:
        fuente = bucle_yolo if args.motor == "yolo" else bucle_camara
        if args.motor == "jetson" and not str(args.camara).startswith(("/dev", "csi")):
            args.camara = "/dev/video" + str(args.camara)
    threading.Thread(target=fuente, args=(args,), daemon=True).start()
    srv = Servidor(("0.0.0.0", args.puerto), Manejador)
    print("Pantalla: http://localhost:{0}  ·  laptop por USB: http://192.168.55.1:{0}".format(args.puerto))
    print("Voz ElevenLabs:", "activada" if os.environ.get("ELEVENLABS_API_KEY") else "NO (falta ELEVENLABS_API_KEY) → voz del navegador")
    print("Claude:", "activado" if os.environ.get("ANTHROPIC_API_KEY") else "no (mensajes de respaldo)")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
