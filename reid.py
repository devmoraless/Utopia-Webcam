"""Re-identificación por APARIENCIA (ropa y silueta), no por cara.

Sirve para que quien sale del cuadro y regresa a los pocos minutos no cuente como visitante nuevo.

Privacidad:
  - No se usa la cara ni ningún rasgo biométrico: OSNet describe la apariencia general del cuerpo
    (colores y texturas de la ropa, silueta) con 512 números.
  - Esos números viven solo en memoria, se borran solos a los `ventana` segundos y nunca se
    guardan en disco. No sirven para saber quién es alguien fuera de ese rato.

Red: OSNet (Zhou et al., ICCV 2019), arquitectura de torchreid (MIT), pesos entrenados en MSMT17.
Los pesos se cargan con torch.load(weights_only=True): solo tensores, sin ejecutar código.
"""
import os
import time

import numpy as np

AQUI = os.path.dirname(os.path.abspath(__file__))


# ------------------------------------------------------------------ red OSNet (torchreid, MIT)
def _construir_osnet(canales, feature_dim=512):
    import torch.nn as nn

    class ConvLayer(nn.Module):
        def __init__(self, ci, co, k, stride=1, padding=0):
            super().__init__()
            self.conv = nn.Conv2d(ci, co, k, stride=stride, padding=padding, bias=False)
            self.bn = nn.BatchNorm2d(co)
            self.relu = nn.ReLU(inplace=True)

        def forward(self, x):
            return self.relu(self.bn(self.conv(x)))

    class Conv1x1(nn.Module):
        def __init__(self, ci, co):
            super().__init__()
            self.conv = nn.Conv2d(ci, co, 1, bias=False)
            self.bn = nn.BatchNorm2d(co)
            self.relu = nn.ReLU(inplace=True)

        def forward(self, x):
            return self.relu(self.bn(self.conv(x)))

    class Conv1x1Linear(nn.Module):
        def __init__(self, ci, co):
            super().__init__()
            self.conv = nn.Conv2d(ci, co, 1, bias=False)
            self.bn = nn.BatchNorm2d(co)

        def forward(self, x):
            return self.bn(self.conv(x))

    class LightConv3x3(nn.Module):
        def __init__(self, ci, co):
            super().__init__()
            self.conv1 = nn.Conv2d(ci, co, 1, bias=False)
            self.conv2 = nn.Conv2d(co, co, 3, padding=1, bias=False, groups=co)
            self.bn = nn.BatchNorm2d(co)
            self.relu = nn.ReLU(inplace=True)

        def forward(self, x):
            return self.relu(self.bn(self.conv2(self.conv1(x))))

    class ChannelGate(nn.Module):
        def __init__(self, c, reduction=16):
            super().__init__()
            self.global_avgpool = nn.AdaptiveAvgPool2d(1)
            self.fc1 = nn.Conv2d(c, c // reduction, 1, bias=True)
            self.relu = nn.ReLU(inplace=True)
            self.fc2 = nn.Conv2d(c // reduction, c, 1, bias=True)
            self.gate_activation = nn.Sigmoid()

        def forward(self, x):
            g = self.gate_activation(self.fc2(self.relu(self.fc1(self.global_avgpool(x)))))
            return x * g

    class OSBlock(nn.Module):
        def __init__(self, ci, co):
            super().__init__()
            m = co // 4
            self.conv1 = Conv1x1(ci, m)
            self.conv2a = LightConv3x3(m, m)
            self.conv2b = nn.Sequential(LightConv3x3(m, m), LightConv3x3(m, m))
            self.conv2c = nn.Sequential(LightConv3x3(m, m), LightConv3x3(m, m), LightConv3x3(m, m))
            self.conv2d = nn.Sequential(LightConv3x3(m, m), LightConv3x3(m, m), LightConv3x3(m, m),
                                        LightConv3x3(m, m))
            self.gate = ChannelGate(m)
            self.conv3 = Conv1x1Linear(m, co)
            self.downsample = Conv1x1Linear(ci, co) if ci != co else None

        def forward(self, x):
            x1 = self.conv1(x)
            x2 = self.gate(self.conv2a(x1)) + self.gate(self.conv2b(x1)) + \
                self.gate(self.conv2c(x1)) + self.gate(self.conv2d(x1))
            x3 = self.conv3(x2)
            ident = self.downsample(x) if self.downsample is not None else x
            return nn.functional.relu(x3 + ident)

    def capa(ci, co, reducir):
        ls = [OSBlock(ci, co), OSBlock(co, co)]
        if reducir:
            ls.append(nn.Sequential(Conv1x1(co, co), nn.AvgPool2d(2, stride=2)))
        return nn.Sequential(*ls)

    class OSNet(nn.Module):
        def __init__(self):
            super().__init__()
            c = canales
            self.conv1 = ConvLayer(3, c[0], 7, stride=2, padding=3)
            self.maxpool = nn.MaxPool2d(3, stride=2, padding=1)
            self.conv2 = capa(c[0], c[1], True)
            self.conv3 = capa(c[1], c[2], True)
            self.conv4 = capa(c[2], c[3], False)
            self.conv5 = Conv1x1(c[3], c[3])
            self.global_avgpool = nn.AdaptiveAvgPool2d(1)
            self.fc = nn.Sequential(nn.Linear(c[3], feature_dim), nn.BatchNorm1d(feature_dim), nn.ReLU(inplace=True))

        def forward(self, x):
            x = self.conv5(self.conv4(self.conv3(self.conv2(self.maxpool(self.conv1(x))))))
            return self.fc(self.global_avgpool(x).flatten(1))

    return OSNet()


CANALES = {"x0_25": (16, 64, 96, 128), "x0_5": (32, 128, 192, 256),
           "x0_75": (48, 192, 288, 384), "x1_0": (64, 256, 384, 512)}


MAX_LOTE = 8      # recortes por llamada a TensorRT


def cargar_osnet(pesos):
    import torch
    variante = next(k for k in CANALES if "_" + k + "_" in "_" + os.path.basename(pesos))
    red = _construir_osnet(CANALES[variante])
    sd = torch.load(pesos, map_location="cpu", weights_only=True)     # solo tensores, no ejecuta código
    sd = sd.get("state_dict", sd)
    sd = {k.replace("module.", "", 1): v for k, v in sd.items() if not k.startswith("classifier.")}
    red.load_state_dict(sd, strict=True)
    return red.eval()


def exportar_trt(pesos, engine):
    """OSNet → ONNX → TensorRT FP16 (lote dinámico 1-8). Se hace una vez por Jetson (~1-2 min)."""
    import tensorrt as trt
    import torch
    onnx = engine[:-7] + ".onnx"
    red = cargar_osnet(pesos)
    torch.onnx.export(red, torch.randn(2, 3, 256, 128), onnx, input_names=["x"], output_names=["v"],
                      dynamic_axes={"x": {0: "n"}, "v": {0: "n"}}, opset_version=17, dynamo=False)
    log = trt.Logger(trt.Logger.WARNING)
    b = trt.Builder(log)
    net = b.create_network(0)
    parser = trt.OnnxParser(net, log)
    with open(onnx, "rb") as f:
        if not parser.parse(f.read()):
            raise RuntimeError("ONNX inválido: " + str(parser.get_error(0)))
    cfg = b.create_builder_config()
    cfg.set_flag(trt.BuilderFlag.FP16)
    cfg.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 1 << 30)
    perfil = b.create_optimization_profile()
    perfil.set_shape("x", (1, 3, 256, 128), (4, 3, 256, 128), (MAX_LOTE, 3, 256, 128))
    cfg.add_optimization_profile(perfil)
    plan = b.build_serialized_network(net, cfg)
    if plan is None:
        raise RuntimeError("TensorRT no pudo construir el engine de OSNet")
    with open(engine, "wb") as f:
        f.write(plan)
    os.remove(onnx)


class _MotorTRT(object):
    def __init__(self, engine, torch):
        import tensorrt as trt
        self.torch = torch
        with open(engine, "rb") as f:
            self.eng = trt.Runtime(trt.Logger(trt.Logger.WARNING)).deserialize_cuda_engine(f.read())
        self.ctx = self.eng.create_execution_context()
        self.stream = torch.cuda.Stream()

    def __call__(self, x):
        torch = self.torch
        x = x.float().contiguous()
        out = torch.empty((x.shape[0], 512), device=x.device, dtype=torch.float32)
        self.ctx.set_input_shape("x", tuple(x.shape))
        self.ctx.set_tensor_address("x", x.data_ptr())
        self.ctx.set_tensor_address("v", out.data_ptr())
        self.stream.wait_stream(torch.cuda.current_stream())
        self.ctx.execute_async_v3(self.stream.cuda_stream)
        torch.cuda.current_stream().wait_stream(self.stream)
        return out


class Apariencia(object):
    """Convierte recortes de personas en vectores de apariencia (512 números, norma 1).
    En la Jetson usa TensorRT FP16 (lo crea solo la primera vez); sin GPU usa PyTorch."""

    def __init__(self, pesos="osnet_x1_0_msmt17.pt", dispositivo="cuda", usar_trt=True):
        import torch
        if not os.path.isabs(pesos) and not os.path.exists(pesos):
            pesos = os.path.join(AQUI, "modelos", "reid", pesos)
        self.dev = torch.device(dispositivo if torch.cuda.is_available() else "cpu")
        self.trt = None
        if usar_trt and self.dev.type == "cuda":
            engine = pesos[:-3] + ".engine"
            if not os.path.exists(engine):
                print("Preparando OSNet en TensorRT (solo la primera vez, ~1-2 min)…", flush=True)
                exportar_trt(pesos, engine)
            self.trt = _MotorTRT(engine, torch)
            self.red = None
        else:
            self.red = cargar_osnet(pesos).to(self.dev)
        self.half = False
        self.media = torch.tensor([0.485, 0.456, 0.406], device=self.dev).view(1, 3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225], device=self.dev).view(1, 3, 1, 1)
        self.torch = torch

    def vectores(self, frame_bgr, cajas_px):
        """cajas_px: [(x1, y1, x2, y2)] en píxeles. Devuelve array (N, 512) normalizado."""
        import cv2
        torch = self.torch
        if len(cajas_px) == 0:
            return np.zeros((0, 512), np.float32)
        h, w = frame_bgr.shape[:2]
        recortes = []
        for x1, y1, x2, y2 in cajas_px:
            x1, y1 = max(0, int(x1)), max(0, int(y1))
            x2, y2 = min(w, int(x2)), min(h, int(y2))
            if x2 - x1 < 4 or y2 - y1 < 8:
                recortes.append(np.zeros((256, 128, 3), np.uint8))
                continue
            recortes.append(cv2.resize(frame_bgr[y1:y2, x1:x2], (128, 256), interpolation=cv2.INTER_LINEAR))
        x = torch.from_numpy(np.stack(recortes)[..., ::-1].copy()).to(self.dev)        # BGR -> RGB
        x = x.permute(0, 3, 1, 2).float().div_(255.0)
        x = (x - self.media) / self.std
        with torch.inference_mode():
            if self.trt is not None:
                v = torch.cat([self.trt(x[i:i + MAX_LOTE]) for i in range(0, len(x), MAX_LOTE)])
            else:
                v = self.red(x).float()
        v = torch.nn.functional.normalize(v, dim=1)
        return v.cpu().numpy()


# ------------------------------------------------------------------ memoria de visitantes
class Memoria(object):
    """Lleva la cuenta de personas DISTINTAS del día y reconoce a quien regresa.

    - Cada ID de ByteTrack junta vectores de sus recortes "buenos" (confianza alta, sin cortarse por
      los lados, sin otra persona encima): los recortes tapados mezclarían a dos personas. Que se
      corten la cabeza o los pies está bien (en un cuarto, de cerca, pasa siempre).
    - Cuando un ID junta `min_muestras` vectores se decide: si se parece a alguien visto en las
      últimas `ventana` horas (parecido ≥ `umbral` y le gana con `margen` al segundo candidato),
      es la misma persona; si no, es un visitante nuevo.
    - De cada persona se guardan varias "vistas" (de frente, de lado, de espaldas...) y se compara
      contra la más parecida, para reconocerla aunque regrese en otra postura.
    - Nadie que está en cuadro al mismo tiempo puede ser la misma persona.
    - Se compara contra la galería Y contra las pistas que se acaban de perder (ByteTrack suele
      cambiar el ID justo ahí: si no, el fragmento nuevo no tendría con quién compararse).
    - Si un ID se va antes de juntar las muestras, decide con lo que tiene (≥3). Si no se parece a
      nadie, cuenta como nuevo solo si estuvo al menos `min_cuadros` cuadros (~2 s): un visitante
      real se queda más; los fragmentos cortos suelen ser alguien ya contado al que se le cambió el ID.
    """

    def __init__(self, umbral=0.80, margen=0.10, ventana=7200.0, min_muestras=15, max_muestras=40,
                 olvidar_tras=1.5, max_vistas=8, min_cuadros=30):
        self.umbral, self.margen, self.ventana = umbral, margen, ventana
        self.min_muestras, self.max_muestras = min_muestras, max_muestras
        self.olvidar_tras = olvidar_tras      # s sin ver un ID para darlo por ido
        self.max_vistas, self.min_cuadros = max_vistas, min_cuadros
        self.ids = {}                         # id ByteTrack -> estado
        self.galeria = {}                     # persona -> {"vistas": [vec, ...], "t": última vez vista}
        self.sig = 1
        self.unicos = 0
        self.reconocidos = 0

    @staticmethod
    def _iou(a, b):
        ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
        iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
        inter = ix * iy
        u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
        return inter / u if u > 0 else 0.0

    def recortes_buenos(self, dets, conf_min=0.5, borde=0.01, iou_max=0.2, alto_min=0.12):
        """dets: [(id, caja_normalizada, conf)]. Devuelve los IDs cuyo recorte sirve para apariencia.
        Solo se descartan los que tocan los LADOS (va entrando o saliendo, medio cuerpo)."""
        buenos = []
        for i, (tid, c, conf) in enumerate(dets):
            if conf < conf_min or c[3] - c[1] < alto_min:
                continue
            if c[0] < borde or c[2] > 1 - borde:
                continue
            if any(self._iou(c, o[1]) > iou_max for j, o in enumerate(dets) if j != i):
                continue
            buenos.append(tid)
        return buenos

    @staticmethod
    def _vec(vecs):
        v = np.mean(vecs, 0)
        return v / (np.linalg.norm(v) + 1e-9)

    def _vistas(self, t, activos, excluir):
        """persona -> vistas: galería + pistas decididas que se acaban de perder (aún no en galería)."""
        vistas = {p: list(g["vistas"]) for p, g in self.galeria.items()
                  if p not in activos and t - g["t"] <= self.ventana}
        for tid, d in self.ids.items():
            if tid in excluir or not d["decidido"] or not d["vecs"] or d["persona"] in activos:
                continue
            vistas.setdefault(d["persona"], []).append(self._vec(d["vecs"]))
        return vistas

    def _decidir(self, tid, d, t, activos, vistos, al_irse=False):
        v = self._vec(d["vecs"]) if d["vecs"] else None
        cands = []
        if v is not None:
            cands = sorted(((max(float(np.dot(v, w)) for w in ws), p)
                            for p, ws in self._vistas(t, activos, set(vistos) | {tid}).items()), reverse=True)
        mejor, cand = cands[0] if cands else (0.0, None)
        segundo = cands[1][0] if len(cands) > 1 else 0.0
        ok = cand is not None and mejor >= self.umbral and mejor - segundo >= self.margen
        info = {"id": tid, "repetido": bool(ok), "parecido": mejor, "con": cand, "segundo": segundo,
                "muestras": len(d["vecs"]), "cuadros": d["n"], "top": cands[:3]}
        if ok:
            d["persona"] = cand
            self.reconocidos += 1
        elif al_irse and d["n"] < self.min_cuadros:
            d["persona"] = None                          # fragmento corto que no se parece a nadie: se ignora
            d["decidido"], d["repetido"] = True, False
            info.update(persona=None, ignorado=True)
            return info
        else:
            d["persona"] = self.sig
            self.sig += 1
            self.unicos += 1
        d["decidido"], d["repetido"] = True, bool(ok)
        activos.add(d["persona"])
        info["persona"] = d["persona"]
        return info

    def actualizar(self, vistos, vectores, t=None):
        """vistos: IDs de ByteTrack en este cuadro. vectores: {id: vector} solo de recortes buenos.
        Devuelve las decisiones tomadas en este cuadro: [{"id", "persona", "repetido", "parecido", ...}]."""
        t = time.time() if t is None else t
        decisiones = []
        for tid in vistos:
            d = self.ids.get(tid)
            if d is None:
                d = self.ids[tid] = {"vecs": [], "persona": None, "decidido": False, "repetido": False,
                                     "t": t, "n": 0}
            d["t"] = t
            d["n"] += 1
            if tid in vectores and len(d["vecs"]) < self.max_muestras:
                d["vecs"].append(vectores[tid])
        activos = {self.ids[tid]["persona"] for tid in vistos if self.ids[tid]["persona"] is not None}
        for tid in vistos:
            d = self.ids[tid]
            if not d["decidido"] and len(d["vecs"]) >= self.min_muestras:
                decisiones.append(self._decidir(tid, d, t, activos, vistos))
        # quien dejó de verse: se decide si faltaba, y su apariencia pasa a la galería
        for tid in list(self.ids):
            d = self.ids[tid]
            if tid in vistos or t - d["t"] <= self.olvidar_tras:
                continue
            if not d["decidido"] and (len(d["vecs"]) >= 3 or d["n"] >= self.min_cuadros):
                if len(d["vecs"]) < 3:
                    d["vecs"] = []                       # muy pocas muestras: no se puede comparar
                decisiones.append(self._decidir(tid, d, t, set(activos), vistos, al_irse=True))
            if d["decidido"] and d["persona"] is not None and d["vecs"]:
                g = self.galeria.setdefault(d["persona"], {"vistas": [], "t": d["t"]})
                g["vistas"] = (g["vistas"] + [self._vec(d["vecs"])])[-self.max_vistas:]
                g["t"] = max(g["t"], d["t"])
            del self.ids[tid]
        for p in [p for p, g in self.galeria.items() if t - g["t"] > self.ventana]:
            del self.galeria[p]
        return decisiones

    def necesita(self, tid):
        """¿Todavía conviene sacarle vectores a este ID? (prioridad: los que aún no se deciden)."""
        d = self.ids.get(tid)
        if d is None or not d["decidido"]:
            return 2
        return 1 if len(d["vecs"]) < self.max_muestras else 0

    def decidido(self, tid):
        d = self.ids.get(tid)
        return d is not None and d["decidido"]

    def repetido(self, tid):
        d = self.ids.get(tid)
        return d is not None and d["repetido"]

    def persona(self, tid):
        d = self.ids.get(tid)
        return d["persona"] if d else None
