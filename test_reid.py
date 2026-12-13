"""Prueba sin cámara ni GPU de la memoria de apariencia (reid.Memoria)."""
import numpy as np

from reid import Memoria

rng = np.random.default_rng(0)


def persona():
    v = rng.normal(size=512)
    return v / np.linalg.norm(v)


def muestra(base, ruido=0.25):
    v = base + rng.normal(size=512) * ruido / np.sqrt(512)
    return v / np.linalg.norm(v)


def pasar(mem, tid, base, t0, n=20, fps=15.0, otros=None):
    """Una persona en cuadro n cuadros. Devuelve (decisiones, t_final)."""
    dec = []
    for i in range(n):
        t = t0 + i / fps
        vistos = [tid] + list(otros or [])
        dec += mem.actualizar(vistos, {tid: muestra(base)}, t=t)
    return dec, t0 + n / fps


A, B = persona(), persona()

# 1) A pasa, se va, y regresa 60 s después con otro ID de ByteTrack: se reconoce (no es visitante nuevo)
m = Memoria()
d1, t = pasar(m, 1, A, 0.0)
assert d1 == [(1, 1, False)]
m.actualizar([], {}, t=t + 2.0)                       # se fue: pasa a la galería
d2, _ = pasar(m, 7, A, t + 60.0)
assert d2 == [(7, 1, True)] and m.repetido(7) and m.unicos == 1 and m.reconocidos == 1

# 2) alguien distinto (B) es visitante nuevo
d3, _ = pasar(m, 8, B, t + 70.0)
assert d3 == [(8, 2, False)] and m.unicos == 2

# 3) nadie que está en cuadro al mismo tiempo puede ser la misma persona
m = Memoria()
pasar(m, 1, A, 0.0)
d, _ = pasar(m, 2, A, 1.4, otros=[1])                 # A sigue visible (ID 1) y aparece un "gemelo"
assert d == [(2, 2, False)]

# 4) dos candidatos casi iguales: no se arriesga, cuenta como nuevo
m = Memoria()
A2 = muestra(A, ruido=0.05)
_, t = pasar(m, 1, A, 0.0)
_, t = pasar(m, 2, A2, t + 0.1)
m.actualizar([], {}, t=t + 2.0)
d, _ = pasar(m, 3, A, t + 10.0)
assert d == [(3, 3, False)], d

# 5) pasó más tiempo que la ventana: se olvidó, cuenta como nuevo
m = Memoria(ventana=60.0)
_, t = pasar(m, 1, A, 0.0)
m.actualizar([], {}, t=t + 2.0)
d, _ = pasar(m, 2, A, t + 120.0)
assert d == [(2, 2, False)]

# 6) con pocas muestras no decide todavía
m = Memoria(min_muestras=15)
d, _ = pasar(m, 1, A, 0.0, n=10)
assert d == [] and not m.decidido(1)

# 7) recortes buenos: fuera los de baja confianza, los que tocan el borde y los encimados
m = Memoria()
dets = [(1, (0.10, 0.20, 0.25, 0.80), 0.9),           # bueno
        (2, (0.50, 0.20, 0.65, 0.80), 0.3),           # baja confianza
        (3, (0.00, 0.20, 0.10, 0.80), 0.9),           # toca el borde
        (4, (0.70, 0.20, 0.85, 0.80), 0.9),           # encimado con 5
        (5, (0.75, 0.20, 0.90, 0.80), 0.9)]
assert m.recortes_buenos(dets) == [1]
print("OK: memoria de apariencia (regresa, nuevo, simultáneos, ambiguo, olvido, pocas muestras, recortes)")
