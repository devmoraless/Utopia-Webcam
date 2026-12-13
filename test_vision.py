"""Prueba sin cámara del conteo por línea (ContadorLinea usa solo la librería estándar)."""
from vision import ContadorLinea


def caminar(c, tid, xs, y=0.5):
    ent = sal = 0
    for x in xs:
        e, s, _ = c.actualizar({tid: (x, y)})
        ent, sal = ent + e, sal + s
    return ent, sal


pasos = [0.2 + i * 0.03 for i in range(21)]          # de 0.2 a 0.8

# 1) cruza de izquierda a derecha: 1 entrada
c = ContadorLinea(pos=0.5, sentido=1)
assert caminar(c, 1, pasos) == (1, 0)
# 2) la misma persona regresa: 1 salida → aforo vuelve a 0
assert caminar(c, 1, pasos[::-1]) == (0, 1)

# 3) alguien parado justo sobre la línea, temblando (±1-2%) mucho rato: no cuenta nada
c = ContadorLinea(pos=0.5)
assert caminar(c, 2, [0.3] * 5 + [0.49, 0.51, 0.48, 0.505, 0.49, 0.495] * 30) == (0, 0)

# 4) aparece ya del otro lado (sin cruzar): no cuenta
c = ContadorLinea(pos=0.5)
assert caminar(c, 3, [0.8] * 10) == (0, 0)

# 5) sentido -1: entrar es ir hacia la izquierda
c = ContadorLinea(pos=0.5, sentido=-1)
assert caminar(c, 4, pasos[::-1]) == (1, 0)

# 6) línea horizontal (eje y)
c = ContadorLinea(pos=0.5, eje="y")
ent = 0
for y in pasos:
    ent += c.actualizar({5: (0.5, y)})[0]
assert ent == 1

# 7) dos personas a la vez + personas únicas
c = ContadorLinea(pos=0.5)
ent = 0
for x in pasos:
    ent += c.actualizar({10: (x, 0.3), 11: (x, 0.7)})[0]
assert ent == 2 and c.unicos == 2

# 8) un ID que dura 1 cuadro (detección falsa) no es persona única ni cruza
c = ContadorLinea(pos=0.5)
c.actualizar({99: (0.4, 0.5)})
for _ in range(5):
    c.actualizar({})
assert c.unicos == 0

# 9) IDs perdidos se olvidan después de max_perdido cuadros
c = ContadorLinea(pos=0.5, max_perdido=3)
c.actualizar({7: (0.2, 0.5)})
for _ in range(5):
    c.actualizar({})
assert 7 not in c.tracks
# 10) titubea: pasa la línea un instante y se regresa → no cruzó
c = ContadorLinea(pos=0.5)
assert caminar(c, 8, [0.3, 0.4, 0.45, 0.49, 0.51, 0.49, 0.45, 0.4]) == (0, 0)

# 11) ByteTrack le cambió el ID justo antes de la línea: el ID nuevo nace pegado (0.48) y cruza → cuenta
c = ContadorLinea(pos=0.5)
caminar(c, 20, [0.2, 0.3, 0.4, 0.45])                 # ID viejo, se pierde antes de cruzar
assert caminar(c, 21, [0.48, 0.49, 0.52, 0.56, 0.6, 0.7]) == (1, 0)

# 12) cruza y desaparece enseguida (sale del cuadro o la tapa alguien): el cruce pendiente cuenta
c = ContadorLinea(pos=0.5)
e, s = caminar(c, 30, [0.3, 0.4, 0.45, 0.49, 0.51])
e2, s2, _ = c.actualizar({})
assert (e + e2, s + s2) == (1, 0)
print("OK: conteo por línea (entradas, salidas, temblor, titubeo, ID cambiado, cruce y se pierde, únicos)")

