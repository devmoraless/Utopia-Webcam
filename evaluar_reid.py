#!/usr/bin/env python3
"""Evalúa la re-identificación por apariencia (reid.py) con videos anotados de MOTChallenge.

Pregunta: cuando aparece un ID nuevo de ByteTrack, ¿la Memoria acierta al decir
"es alguien que ya estaba" o "es un visitante nuevo"?

  - precisión: de las veces que dijo "ya estaba", cuántas era de verdad la misma persona
    (un error aquí = dejar de contar a un visitante real; es lo más importante).
  - recall: de los IDs nuevos que en realidad eran alguien que ya había pasado, cuántos reconoció.
  - visitantes: cuántos cuenta el sistema sin memoria / con memoria vs. cuántos hay de verdad.

    D=~/datasets-mot
    ~/utopia-env/bin/python evaluar_reid.py $D/MOT16/train/MOT16-{02,04,09} $D/MOT20/train/MOT20-0{1,2}
"""
import argparse
import os
import sys

import numpy as np

AQUI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, AQUI)
import evaluar  # noqa: E402
from reid import Memoria  # noqa: E402


def iou_xyxy(a, b):
    ix = np.maximum(0, np.minimum(a[:, None, 2], b[None, :, 2]) - np.maximum(a[:, None, 0], b[None, :, 0]))
    iy = np.maximum(0, np.minimum(a[:, None, 3], b[None, :, 3]) - np.maximum(a[:, None, 1], b[None, :, 1]))
    inter = ix * iy
    aa = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    bb = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / (aa[:, None] + bb[None, :] - inter + 1e-9)


def pistas(info, frames, dets, cfg):
    """ByteTrack sobre la caché → {frame: [(id, caja_px, conf)]}."""
    from ultralytics.engine.results import Boxes
    from ultralytics.trackers.byte_tracker import BYTETracker
    from ultralytics.utils import IterableSimpleNamespace
    bt = BYTETracker(IterableSimpleNamespace(**cfg["bt"]))
    out = {}
    for f, d in zip(frames, dets):
        d = d[d[:, 4] >= cfg["conf"]]
        data = np.concatenate([d, np.zeros((len(d), 1), np.float32)], 1)
        tr = bt.update(Boxes(data, (info["h"], info["w"])))
        out[f] = [(int(r[4]), r[:4].astype(np.float32), float(r[5])) for r in tr]
    return out


def vectores_video(info, hyp, modelo_reid, cache_dir):
    """Vectores de apariencia de los recortes buenos de cada cuadro (en caché, solo números)."""
    os.makedirs(cache_dir, exist_ok=True)
    ruta = os.path.join(cache_dir, "{}_{}.npz".format(info["nombre"], os.path.basename(modelo_reid).split(".")[0]))
    if os.path.exists(ruta):
        z = np.load(ruta, allow_pickle=True)
        return z["v"].item()
    import cv2
    from reid import Apariencia
    ap = Apariencia(modelo_reid)
    mem = Memoria()
    W, H = float(info["w"]), float(info["h"])
    res = {}
    for f in sorted(hyp):
        dets = [(tid, (b[0] / W, b[1] / H, b[2] / W, b[3] / H), c) for tid, b, c in hyp[f]]
        buenos = mem.recortes_buenos(dets)
        if not buenos:
            continue
        img = cv2.imread(os.path.join(info["img"], "{:06d}{}".format(f, info["ext"])))
        cajas = [b for tid, b, _ in hyp[f] if tid in buenos]
        vs = ap.vectores(img, cajas)
        res[f] = {tid: v.astype(np.float16) for tid, v in zip(buenos, vs)}
    np.savez(ruta, v=np.array(res, dtype=object))
    return res


def gt_de_pistas(info, hyp):
    """Asigna a cada ID de ByteTrack la persona real (GT) con la que más coincide."""
    gt = info["gt"]
    votos = {}
    for f, filas in hyp.items():
        g = gt[(gt[:, 0] == f) & (gt[:, 6] == 1) & (gt[:, 7] == 1)]
        if not len(g) or not filas:
            continue
        gb = np.c_[g[:, 2], g[:, 3], g[:, 2] + g[:, 4], g[:, 3] + g[:, 5]]
        hb = np.array([b for _, b, _ in filas])
        m = iou_xyxy(hb, gb)
        for i, (tid, _, _) in enumerate(filas):
            j = int(np.argmax(m[i]))
            if m[i, j] >= 0.5:
                votos.setdefault(tid, {}).setdefault(int(g[j, 1]), 0)
                votos[tid][int(g[j, 1])] += 1
    total = {tid: sum(1 for f in hyp.values() for t, _, _ in f if t == tid) for tid in votos}
    return {tid: max(v, key=v.get) for tid, v in votos.items() if max(v.values()) >= 0.5 * total[tid]}


def simular(info, hyp, vecs, gtid, **kw):
    mem = Memoria(**kw)
    decisiones = []
    for f in sorted(hyp):
        vistos = [tid for tid, _, _ in hyp[f]]
        vv = {tid: v.astype(np.float32) for tid, v in vecs.get(f, {}).items()}
        for d in mem.actualizar(vistos, vv, t=f / info["fps"]):
            decisiones.append((d["id"], d["persona"], d["repetido"]))
    # verdad: un ID "ya estaba" si su persona real ya apareció en un ID decidido antes
    vistas, ok_rep, mal_rep, falt = set(), 0, 0, 0
    por_persona = {}
    for tid, persona, rep in decisiones:
        g = gtid.get(tid)
        realmente = g is not None and g in vistas
        if rep:
            # acierto solo si la persona asignada contiene a esa misma persona real
            if g is not None and g in por_persona.get(persona, set()):
                ok_rep += 1
            else:
                mal_rep += 1
        elif realmente:
            falt += 1
        if g is not None:
            vistas.add(g)
            por_persona.setdefault(persona, set()).add(g)
    reales = len({gtid[t] for t, _, _ in decisiones if t in gtid})
    return dict(ok=ok_rep, mal=mal_rep, falt=falt, reales=reales, sin_memoria=len(decisiones),
                con_memoria=len({p for _, p, _ in decisiones}), posibles=ok_rep + falt)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("seqs", nargs="+")
    ap.add_argument("--modelo", default=os.path.join(AQUI, "modelos", "yolo11n-pose-960.engine"))
    ap.add_argument("--imgsz", type=int, default=960)
    ap.add_argument("--reid", default="osnet_x1_0_msmt17.pt")
    ap.add_argument("--umbrales", default="0.75,0.8,0.85,0.9")
    ap.add_argument("--margen", type=float, default=0.10)
    ap.add_argument("--cache", default=os.path.join(os.path.expanduser("~"), "datasets-mot", "cache"))
    args = ap.parse_args()

    datos = []
    for ruta in args.seqs:
        info = evaluar.leer_seq(ruta.rstrip("/"))
        paso = max(1, int(round(info["fps"] / 15.0)))
        frames, dets, _ = evaluar.cachear(info, args.modelo, args.imgsz, paso, args.cache)
        hyp = pistas(info, frames, dets, evaluar.CONFIGS["actual"])
        vecs = vectores_video(info, hyp, args.reid, os.path.join(args.cache, "reid"))
        datos.append((info, hyp, vecs, gt_de_pistas(info, hyp)))
        print("listo", info["nombre"], flush=True)

    print("\nReID {}  margen {}".format(args.reid, args.margen))
    print("{:>7} {:>10} {:>8} {:>8} {:>10} {:>14}".format("umbral", "precisión", "recall", "errores", "reconocidos",
                                                          "visitantes s/m→c/m (reales)"))
    for u in [float(x) for x in args.umbrales.split(",")]:
        tot = dict(ok=0, mal=0, falt=0, reales=0, sin_memoria=0, con_memoria=0, posibles=0)
        for info, hyp, vecs, gtid in datos:
            r = simular(info, hyp, vecs, gtid, umbral=u, margen=args.margen)
            for k in tot:
                tot[k] += r[k]
        rep = tot["ok"] + tot["mal"]
        print("{:>7.2f} {:>10} {:>8} {:>8d} {:>10d}   {:>5d} → {:<5d} ({})".format(
            u, "{:.1%}".format(tot["ok"] / rep) if rep else "—",
            "{:.1%}".format(tot["ok"] / tot["posibles"]) if tot["posibles"] else "—",
            tot["mal"], rep, tot["sin_memoria"], tot["con_memoria"], tot["reales"]))


if __name__ == "__main__":
    main()
