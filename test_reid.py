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


def pasar(mem, tid, base, t0, n=20, fps=15.0, otros=None, con_vector=True):
    """Una persona en cuadro n cuadros. Devuelve ([(id, persona, repetido)], t_final)."""
    dec = []
    for i in range(n):
        t = t0 + i / fps
        vistos = [tid] + list(otros or [])
        dec += mem.actualizar(vistos, {tid: muestra(base)} if con_vector else {}, t=t)
    return [(d["id"], d["persona"], d["repetido"]) for d in dec], t0 + n / fps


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

# 4) dos personas casi iguales (en cuadro al mismo tiempo, así que son dos); luego regresa una:
#    no se sabe cuál de las dos es → no se arriesga, cuenta como nueva
m = Memoria()
A2 = muestra(A, ruido=0.05)
for i in range(20):
    m.actualizar([1, 2], {1: muestra(A), 2: muestra(A2)}, t=i / 15.0)
assert m.unicos == 2
m.actualizar([], {}, t=5.0)
d, _ = pasar(m, 3, A, 10.0)
assert d == [(3, 3, False)], d

# 5) pasó más tiempo que la ventana: se olvidó, cuenta como nuevo
m = Memoria(ventana=60.0)
_, t = pasar(m, 1, A, 0.0)
m.actualizar([], {}, t=t + 2.0)
d, _ = pasar(m, 2, A, t + 120.0)
assert d == [(2, 2, False)]

# 6) con pocas muestras no decide todavía; si se va tras un buen rato (≥2 s) con ≥3 muestras,
#    decide con lo que tiene y cuenta
m = Memoria(min_muestras=15)
d, t = pasar(m, 1, A, 0.0, n=10)
assert d == [] and not m.decidido(1)
_, t = pasar(m, 1, A, t, n=30, con_vector=False)     # sigue 2 s más sin recortes buenos
dec = m.actualizar([], {}, t=t + 2.0)
assert [(x["id"], x["persona"], x["repetido"]) for x in dec] == [(1, 1, False)]

# 6b) estuvo un buen rato pero nunca hubo recorte bueno: cuenta como nuevo; un instante suelto se ignora
m = Memoria()
_, t = pasar(m, 1, A, 0.0, n=40, con_vector=False)
assert [x["persona"] for x in m.actualizar([], {}, t=t + 2.0)] == [1]
_, t = pasar(m, 2, B, t + 3.0, n=3, con_vector=False)
assert m.actualizar([], {}, t=t + 2.0) == [] and m.unicos == 1

# 6c) varias vistas: de frente (V1) → de lado (V2, parecido 0.89 con V1) → de espaldas (V3: 0.89 con V2
#     pero solo ~0.80 con V1). Se reconoce gracias a la vista de lado guardada.
def mezcla(v, k=0.5):
    w = v + k * persona()
    return w / np.linalg.norm(w)


V1 = persona()
V2 = mezcla(V1)
V3 = mezcla(V2)
assert float(np.dot(V1, V3)) < 0.85 < float(np.dot(V2, V3))
m = Memoria()
_, t = pasar(m, 1, V1, 0.0)
m.actualizar([], {}, t=t + 2.0)
d, t = pasar(m, 2, V2, t + 10.0)                      # regresa de lado: misma persona
assert d == [(2, 1, True)], d
m.actualizar([], {}, t=t + 2.0)                       # se guarda también la vista de lado
d, _ = pasar(m, 3, V3, t + 10.0)                      # regresa de espaldas
assert d == [(3, 1, True)], d

# 7) recortes buenos: fuera los de baja confianza, los que tocan el borde y los encimados
m = Memoria()
dets = [(1, (0.10, 0.20, 0.25, 0.80), 0.9),           # bueno
        (2, (0.50, 0.20, 0.65, 0.80), 0.3),           # baja confianza
        (3, (0.00, 0.20, 0.10, 0.80), 0.9),           # toca el borde
        (4, (0.70, 0.20, 0.85, 0.80), 0.9),           # encimado con 5
        (5, (0.75, 0.20, 0.90, 0.80), 0.9)]
assert m.recortes_buenos(dets) == [1]
# de cerca se cortan la cabeza o los pies (toca arriba/abajo): sí sirve
assert m.recortes_buenos([(1, (0.3, 0.0, 0.6, 1.0), 0.9)]) == [1]
# 6d) ByteTrack cambia el ID y el fragmento nuevo aparece antes de que el viejo pase a la galería:
#     se compara con la pista recién perdida y es la misma persona
m = Memoria()
_, t = pasar(m, 1, A, 0.0)
d, t = pasar(m, 2, A, t + 0.2)                        # 0.2 s después (el ID 1 aún no llega a la galería)
assert d == [(2, 1, True)], d

# 6e) fragmento corto (1 s) que no se parece a nadie: se ignora, no suma visitante
m = Memoria()
_, t = pasar(m, 1, A, 0.0)
_, t = pasar(m, 2, B, t + 0.5, n=6)                   # 6 cuadros con apariencia distinta
dec = m.actualizar([], {}, t=t + 2.0)
assert m.unicos == 1 and any(x.get("ignorado") for x in dec), dec

print("OK: memoria de apariencia (regresa, nuevo, simultáneos, ambiguo, olvido, pocas muestras, vistas, recortes)")
