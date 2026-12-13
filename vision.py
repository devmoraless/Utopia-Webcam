"""Visión de la Utopía: YOLO11n-pose (TensorRT FP16, 960) + ByteTrack + conteo por línea virtual.

Privacidad: los cuadros de la cámara solo viven en memoria el tiempo de procesarlos.
No se guardan imágenes, video, rostros ni recortes: solo números (IDs temporales y contadores).
La ventana de video solo se abre con --ver (modo debug) y tampoco se graba.
"""
import os
import time

AQUI = os.path.dirname(os.path.abspath(__file__))
TRACKER = os.path.join(AQUI, "bytetrack_utopia.yaml")

# Índices COCO de los puntos del cuerpo que usan los detectores de saludo y corazón
KP = {"nose": 0, "left_shoulder": 5, "right_shoulder": 6, "left_wrist": 9, "right_wrist": 10}


class ContadorLinea(object):
    """Cuenta cruces de una línea virtual por ID de ByteTrack.

    eje="x": línea vertical en x=pos (la gente camina de izquierda a derecha o al revés).
    eje="y": línea horizontal en y=pos (la gente camina hacia la cámara o alejándose).
    sentido=1: entrar es moverse hacia valores mayores (derecha / abajo); -1 al revés.

    Confirmación en el tiempo (en vez de una banda muerta): al pasar la línea el cruce queda
    pendiente y se confirma cuando la persona se aleja `margen` del otro lado, o sigue ahí
    `confirmar` cuadros seguidos. Si regresa antes, se cancela: quien se queda parado encima de
    la línea no suma y resta 20 veces, y un ID que nace pegado a la línea (porque ByteTrack lo
    cambió) sí cuenta su cruce.
    """

    def __init__(self, pos=0.5, eje="x", sentido=1, margen=0.03, confirmar=3, min_visto=3, max_perdido=90):
        self.pos, self.eje, self.sentido = pos, eje, sentido
        self.margen, self.confirmar = margen, confirmar
        self.min_visto, self.max_perdido = min_visto, max_perdido
        self.tracks = {}            # id -> {"lado", "pend", "n", "visto", "perdido", "unico"}
        self.unicos = 0             # personas distintas vistas (IDs confirmados)
        self.entraron = []

    def _cruce(self, t, lado):
        t["lado"], t["pend"], t["n"] = lado, None, 0
        if t["visto"] < self.min_visto:
            return 0, 0
        return (1, 0) if lado == self.sentido else (0, 1)

    def actualizar(self, centros):
        """centros: {track_id: (x, y)} normalizados 0-1. Devuelve (entradas, salidas, nuevos_unicos).
        Los IDs que entraron en este cuadro quedan en self.entraron."""
        entradas = salidas = nuevos = 0
        self.entraron = []
        for tid, c in centros.items():
            t = self.tracks.get(tid)
            if t is None:
                t = self.tracks[tid] = {"lado": None, "pend": None, "n": 0, "visto": 0, "perdido": 0, "unico": False}
            t["visto"] += 1
            t["perdido"] = 0
            if not t["unico"] and t["visto"] >= self.min_visto:
                t["unico"] = True
                self.unicos += 1
                nuevos += 1
            v = c[0] if self.eje == "x" else c[1]
            lado = 1 if v >= self.pos else -1
            if t["lado"] is None:
                t["lado"] = lado
            elif lado != t["lado"]:
                if t["pend"] != lado:
                    t["pend"], t["n"] = lado, 0
                t["n"] += 1
                if abs(v - self.pos) >= self.margen or t["n"] >= self.confirmar:
                    e, s = self._cruce(t, lado)
                    entradas, salidas = entradas + e, salidas + s
                    if e:
                        self.entraron.append(tid)
            else:
                t["pend"], t["n"] = None, 0          # regresó: no cruzó
        for tid in list(self.tracks):
            if tid not in centros:
                t = self.tracks[tid]
                t["perdido"] += 1
                if t["perdido"] == 1 and t["pend"] is not None:   # cruzó y se perdió de vista: cuenta
                    e, s = self._cruce(t, t["pend"])
                    entradas, salidas = entradas + e, salidas + s
                    if e:
                        self.entraron.append(tid)
                if t["perdido"] > self.max_perdido:
                    del self.tracks[tid]
        return entradas, salidas, nuevos

    def visibles(self):
        return sum(1 for t in self.tracks.values() if t["perdido"] == 0 and t["visto"] >= self.min_visto)


def resolver_modelo(ruta, imgsz=960):
    """Busca el modelo también en modelos/. Si falta el .engine, avisa cómo exportarlo y usa el .pt."""
    if not os.path.isabs(ruta) and not os.path.exists(ruta):
        ruta = os.path.join(AQUI, "modelos", ruta)
    if ruta.endswith(".engine") and not os.path.exists(ruta):
        pt = os.path.join(AQUI, "modelos", "yolo11n-pose.pt")
        print("Aviso: no encontré {} → uso {} en PyTorch (más lento). Para TensorRT:\n"
              "  cd modelos && ~/utopia-env/bin/yolo export model=yolo11n-pose.pt format=engine half=True "
              "imgsz={} device=0 workspace=2 && mv yolo11n-pose.engine {}".format(
                  ruta, pt, imgsz, os.path.basename(ruta)))
        return pt if os.path.exists(pt) else "yolo11n-pose.pt"
    return ruta


def abrir_camara(fuente, ancho, alto, fps=30):
    import cv2
    cam = int(fuente) if str(fuente).isdigit() else fuente
    cap = cv2.VideoCapture(cam, cv2.CAP_V4L2) if isinstance(cam, int) or str(cam).startswith("/dev/") \
        else cv2.VideoCapture(cam)
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, ancho)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, alto)
    cap.set(cv2.CAP_PROP_FPS, fps)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)      # siempre el cuadro más reciente, sin retraso
    return cap


class Vision(object):
    """Lee la cámara y entrega, por cuadro, la lista de personas con su ID de ByteTrack."""

    def __init__(self, modelo, camara="0", ancho=1280, alto=720, imgsz=960, umbral=0.35,
                 dispositivo=0, tracker=TRACKER):
        from ultralytics import YOLO
        self.ruta = resolver_modelo(modelo, imgsz)
        self.modelo = YOLO(self.ruta, task="pose")
        self.camara, self.ancho, self.alto = camara, ancho, alto
        self.imgsz, self.umbral, self.tracker = imgsz, umbral, tracker
        self.dispositivo = 0 if dispositivo is None else dispositivo
        self.cap = None
        self.ultimo = None          # último resultado, solo para la ventana de debug
        self.etiquetas = []         # (caja, id) para la ventana de debug
        self.frame = None           # cuadro actual, solo en memoria (para los recortes de apariencia)

    def abrir(self):
        self.cap = abrir_camara(self.camara, self.ancho, self.alto)
        return self.cap.isOpened()

    def leer(self):
        """Devuelve (ok, personas). personas: [{"id", "c", "kp", "brazos", "caja"}] normalizados."""
        ok, frame = self.cap.read()
        if not ok:
            return False, []
        self.frame = frame
        res = self.modelo.track(frame, persist=True, tracker=self.tracker, imgsz=self.imgsz,
                                conf=min(self.umbral, 0.1), classes=[0], device=self.dispositivo,
                                verbose=False, save=False)[0]
        self.ultimo = res
        # conf bajo a propósito: ByteTrack usa las detecciones débiles (0.1-0.35) para no soltar a
        # quien gira o queda medio tapado; los umbrales reales están en bytetrack_utopia.yaml
        personas = []
        self.etiquetas = []
        if res.boxes is None or res.boxes.id is None:
            return True, personas
        ids = res.boxes.id.int().cpu().tolist()
        cajas = res.boxes.xyxyn.cpu().tolist()
        confs = res.boxes.conf.cpu().tolist()
        xyn = res.keypoints.xyn.cpu().numpy() if res.keypoints is not None else None
        cf = res.keypoints.conf.cpu().numpy() if res.keypoints is not None and res.keypoints.conf is not None else None
        for i, tid in enumerate(ids):
            x1, y1, x2, y2 = cajas[i]
            kp = {}
            if xyn is not None:
                for nombre, j in KP.items():
                    x, y = float(xyn[i][j][0]), float(xyn[i][j][1])
                    if (cf is None or cf[i][j] > 0.4) and (x > 0 or y > 0):
                        kp[nombre] = (x, y)
            # brazos para el saludo: más permisivo que kp (de cerca un hombro se corta y la mano que
            # se agita sale borrosa → confianza baja). Si falta un hombro, la escala sale de la caja.
            pt = {}
            if xyn is not None:
                for nombre, j in KP.items():
                    x, y = float(xyn[i][j][0]), float(xyn[i][j][1])
                    c = 1.0 if cf is None else float(cf[i][j])
                    if c > (0.25 if "wrist" in nombre else 0.3) and (x > 0 or y > 0):
                        pt[nombre] = (x, y)
            if "left_shoulder" in pt and "right_shoulder" in pt:
                ancho = abs(pt["left_shoulder"][0] - pt["right_shoulder"][0])
            else:
                ancho = 0.5 * (x2 - x1)
            brazos = [(pt[lado + "_wrist"], pt[lado + "_shoulder"], max(ancho, 0.5 * (x2 - x1) * 0.6), lado)
                      for lado in ("left", "right") if lado + "_wrist" in pt and lado + "_shoulder" in pt]
            # centro de la caja: estable aunque no se vean los hombros
            personas.append({"id": tid, "c": ((x1 + x2) / 2, (y1 + y2) / 2), "kp": kp,
                             "brazos": brazos, "caja": (x1, y1, x2, y2), "conf": confs[i]})
            self.etiquetas.append(((x1, y1, x2, y2), tid))
        return True, personas

    def mostrar(self, texto, personas=None):
        """Ventana de debug (solo con --debug): cajas con el ID de ByteTrack y la persona. No guarda nada."""
        import cv2
        if self.ultimo is None:
            return
        img = self.ultimo.plot(labels=False, conf=False, boxes=False)
        h, w = img.shape[:2]
        for (x1, y1, x2, y2), tid in self.etiquetas:
            p1, p2 = (int(x1 * w), int(y1 * h)), (int(x2 * w), int(y2 * h))
            pid = (personas or {}).get(tid)
            color = (80, 200, 60) if pid else (0, 200, 255)
            cv2.rectangle(img, p1, p2, color, 2)
            etiqueta = "persona {}".format(pid) if pid else "id {} (viendo...)".format(tid)
            cv2.putText(img, etiqueta, (p1[0] + 4, max(p1[1] + 22, 22)), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
        cv2.putText(img, texto, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 4)
        cv2.putText(img, texto, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        cv2.imshow("Utopia - debug (no se graba)", img)
        cv2.waitKey(1)

    def cerrar(self):
        if self.cap is not None:
            self.cap.release()
        try:
            import cv2
            cv2.destroyAllWindows()
        except Exception:
            pass
