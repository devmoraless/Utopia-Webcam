"""Seguimiento de personas y detección del gesto de saludo (Python 3.6, solo librería estándar).

Saludo = una muñeca por ENCIMA del hombro que se mueve de lado a lado
(al menos 2 cambios de dirección con amplitud suficiente en ~1.5 s).
Las posiciones vienen normalizadas 0-1; la amplitud se mide en "anchos de hombro"
para que funcione igual cerca o lejos de la cámara.
"""
import math
import time


class Rastreador(object):
    """Asigna IDs estables a las personas para no contarlas dos veces."""

    def __init__(self, max_dist=0.18, max_perdido=15, min_visto=4):
        self.sig = 0
        self.objs = {}
        self.max_dist, self.max_perdido, self.min_visto = max_dist, max_perdido, min_visto

    def actualizar(self, centros):
        """centros: [(x, y)] normalizados. Devuelve (nuevos_confirmados, ids_por_centro)."""
        ids = [None] * len(centros)
        libres = list(range(len(centros)))
        for oid in list(self.objs):
            o = self.objs[oid]
            mejor, dmin = None, self.max_dist
            for i in libres:
                d = math.hypot(centros[i][0] - o["c"][0], centros[i][1] - o["c"][1])
                if d < dmin:
                    mejor, dmin = i, d
            if mejor is None:
                o["perdido"] += 1
                if o["perdido"] > self.max_perdido:
                    del self.objs[oid]
            else:
                o["c"], o["perdido"] = centros[mejor], 0
                o["visto"] += 1
                ids[mejor] = oid
                libres.remove(mejor)
        for i in libres:
            self.objs[self.sig] = {"c": centros[i], "perdido": 0, "visto": 1, "contado": False, "lado": None}
            ids[i] = self.sig
            self.sig += 1
        nuevos = 0
        for o in self.objs.values():
            if not o["contado"] and o["visto"] >= self.min_visto:
                o["contado"] = True
                nuevos += 1
        return nuevos, ids

    def visibles(self):
        return sum(1 for o in self.objs.values() if o["perdido"] == 0 and o["visto"] >= self.min_visto)


class DetectorSaludo(object):
    """Saludo = una muñeca a la altura del hombro o más arriba que va de lado a lado.
    Tolera cuadros sueltos sin muñeca (mano borrosa al agitarla) y uno que otro cuadro abajo."""

    def __init__(self, ventana=1.6, min_cambios=2, min_amp=0.25, enfriamiento=4.0, holgura=0.25, abajo_max=3):
        self.hist = {}          # (id, lado) -> [(t, x_rel)]
        self.abajo = {}         # (id, lado) -> cuadros seguidos con la mano abajo
        self.ultimo = {}        # id -> t del último saludo
        self.ventana, self.min_cambios = ventana, min_cambios
        self.min_amp, self.enfriamiento = min_amp, enfriamiento
        self.holgura, self.abajo_max = holgura, abajo_max

    def actualizar(self, pid, brazos, t=None):
        """brazos: lista de (muneca_xy, hombro_xy, ancho_hombros[, lado]) para cada brazo visible.
        Devuelve True si esta persona acaba de saludar."""
        t = time.time() if t is None else t
        saludo = False
        for i, b in enumerate(brazos):
            mu, ho, ancho = b[:3]
            k = (pid, b[3] if len(b) > 3 else i)
            h = self.hist.setdefault(k, [])
            ancho = max(ancho, 1e-3)
            if mu[1] < ho[1] + self.holgura * ancho:      # a la altura del hombro o arriba (y crece hacia abajo)
                self.abajo[k] = 0
                h.append((t, (mu[0] - ho[0]) / ancho))
            else:
                self.abajo[k] = self.abajo.get(k, 0) + 1
                if self.abajo[k] >= self.abajo_max:       # bajó la mano de verdad
                    del h[:]
            while h and t - h[0][0] > self.ventana:
                h.pop(0)
            if len(h) >= 4 and self._oscila([x for _, x in h]):
                if t - self.ultimo.get(pid, -1e9) > self.enfriamiento:
                    self.ultimo[pid] = t
                    saludo = True
                del h[:]
        return saludo

    def _oscila(self, xs):
        cambios, dir_prev, ext = 0, 0, xs[0]
        amp_ok = (max(xs) - min(xs)) >= self.min_amp
        for x in xs[1:]:
            d = x - ext
            if abs(d) < 0.08:                        # ignora temblorcitos
                continue
            dir_act = 1 if d > 0 else -1
            if dir_prev and dir_act != dir_prev:
                cambios += 1
            dir_prev, ext = dir_act, x
        return amp_ok and cambios >= self.min_cambios

    def limpiar(self, ids_vivos):
        vivos = set(ids_vivos)
        for k in list(self.hist):
            if k[0] not in vivos:
                del self.hist[k]
                self.abajo.pop(k, None)


class DetectorCorazon(object):
    """Corazón con los brazos: las dos muñecas juntas y por encima de los hombros,
    sostenidas ~0.5 s (así no se confunde con un saludo ni con alguien que se estira un instante)."""

    def __init__(self, sostener=0.5, max_sep=0.9, enfriamiento=5.0):
        self.desde = {}
        self.ultimo = {}
        self.sostener, self.max_sep, self.enfriamiento = sostener, max_sep, enfriamiento

    def actualizar(self, pid, kp, t=None):
        """kp: dict con left/right_wrist y left/right_shoulder normalizados. True si acaba de hacer corazón."""
        t = time.time() if t is None else t
        req = ("left_wrist", "right_wrist", "left_shoulder", "right_shoulder")
        if not all(k in kp for k in req):
            self.desde.pop(pid, None)
            return False
        ancho = max(abs(kp["left_shoulder"][0] - kp["right_shoulder"][0]), 1e-3)
        hombros_y = min(kp["left_shoulder"][1], kp["right_shoulder"][1])
        lw, rw = kp["left_wrist"], kp["right_wrist"]
        juntas = math.hypot(lw[0] - rw[0], lw[1] - rw[1]) / ancho < self.max_sep
        arriba = lw[1] < hombros_y - 0.3 * ancho and rw[1] < hombros_y - 0.3 * ancho
        if juntas and arriba:
            ini = self.desde.setdefault(pid, t)
            if t - ini >= self.sostener and t - self.ultimo.get(pid, -1e9) > self.enfriamiento:
                self.ultimo[pid] = t
                self.desde.pop(pid, None)
                return True
        else:
            self.desde.pop(pid, None)
        return False

    def limpiar(self, ids_vivos):
        vivos = set(ids_vivos)
        for k in list(self.desde):
            if k not in vivos:
                del self.desde[k]
