"""Prueba sin cámara del detector de saludo."""
import math
from gestos import DetectorSaludo, Rastreador

d = DetectorSaludo()
hombro, ancho = (0.5, 0.5), 0.2

# 1) saludo: muñeca arriba del hombro, oscilando 2.5 Hz con amplitud ±0.5 anchos
ok = False
for i in range(30):
    t = i / 15.0
    mu = (0.5 + 0.1 * math.sin(2 * math.pi * 2.5 * t), 0.3)
    ok = d.actualizar(1, [(mu, hombro, ancho)], t) or ok
assert ok, "no detectó el saludo"

# 2) mano levantada quieta: NO es saludo
d2, ok2 = DetectorSaludo(), False
for i in range(30):
    ok2 = d2.actualizar(2, [((0.52, 0.3), hombro, ancho)], i / 15.0) or ok2
assert not ok2, "falso positivo con mano quieta"

# 3) brazo abajo moviéndose (caminando): NO es saludo
d3, ok3 = DetectorSaludo(), False
for i in range(30):
    t = i / 15.0
    mu = (0.5 + 0.1 * math.sin(2 * math.pi * 2.5 * t), 0.8)
    ok3 = d3.actualizar(3, [(mu, hombro, ancho)], t) or ok3
assert not ok3, "falso positivo con brazo abajo"

# 4) rastreador: la misma persona moviéndose conserva su id y se cuenta una vez
r, total = Rastreador(min_visto=2), 0
for i in range(10):
    n, ids = r.actualizar([(0.3 + i * 0.01, 0.5)])
    total += n
assert total == 1 and ids[0] == 0
# 4b) saludo real de cerca: mano borrosa (faltan cuadros), a la altura del hombro, un cuadro abajo,
#     y solo un brazo visible (sin el otro hombro) con su lado: igual se detecta, rápido (< 1.2 s)
d4, cuando = DetectorSaludo(), None
for i in range(30):
    t = i / 15.0
    if i % 3 == 1:
        continue                                   # cuadro sin muñeca
    y = 0.52 if i == 7 else (0.6 if i == 10 else 0.45)
    mu = (0.5 + 0.06 * math.sin(2 * math.pi * 2.5 * t), y)
    if d4.actualizar(1, [(mu, hombro, ancho, "right")], t) and cuando is None:
        cuando = t
assert cuando is not None and cuando < 1.2, cuando

# 4c) dos brazos visibles pero solo uno saluda: los lados no se mezclan (antes el índice cambiaba)
d5, ok5 = DetectorSaludo(), False
for i in range(30):
    t = i / 15.0
    mu = (0.5 + 0.1 * math.sin(2 * math.pi * 2.5 * t), 0.3)
    brazos = [((0.3, 0.8), (0.4, 0.5), ancho, "left")] if i % 2 else []
    brazos.append((mu, hombro, ancho, "right"))
    ok5 = d5.actualizar(1, brazos, t) or ok5
assert ok5

# 4d) se rasca la cabeza / se acomoda el pelo (mano arriba, movimiento chiquito): NO
d6, ok6 = DetectorSaludo(), False
for i in range(45):
    t = i / 15.0
    mu = (0.5 + 0.02 * math.sin(2 * math.pi * 3 * t), 0.3)
    ok6 = d6.actualizar(1, [(mu, hombro, ancho, "right")], t) or ok6
assert not ok6
print("OK: saludo detectado, sin falsos positivos, rastreador estable")

# 5) corazón: manos juntas arriba de la cabeza, sostenidas
from gestos import DetectorCorazon
dc, okc = DetectorCorazon(), False
kp = {"left_shoulder": (0.6, 0.5), "right_shoulder": (0.4, 0.5), "left_wrist": (0.51, 0.25), "right_wrist": (0.49, 0.25)}
for i in range(15):
    okc = dc.actualizar(5, kp, i / 15.0) or okc
assert okc, "no detectó el corazón"
# 6) brazos arriba pero separados (tipo 'goool'): NO es corazón
dc2, okc2 = DetectorCorazon(), False
kp2 = dict(kp, left_wrist=(0.75, 0.25), right_wrist=(0.25, 0.25))
for i in range(15):
    okc2 = dc2.actualizar(6, kp2, i / 15.0) or okc2
assert not okc2, "falso positivo con brazos separados"
# 7) un instante (menos de 0.5 s): NO
dc3, okc3 = DetectorCorazon(), False
for i in range(4):
    okc3 = dc3.actualizar(7, kp, i / 15.0) or okc3
assert not okc3, "falso positivo instantáneo"
print("OK: corazón detectado, sin falsos positivos")
