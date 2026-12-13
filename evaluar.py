#!/usr/bin/env python3
"""Evalúa la visión de la Utopía con videos anotados (formato MOTChallenge: MOT16/17/20).

Mide, contra la anotación hecha a mano:
  - IDF1 y cambios de ID (ID switches): ¿la misma persona conserva su ID?
  - MOTA, precisión y recall de la detección.
  - Conteo por línea: entradas/salidas que da el sistema vs. los cruces reales.
  - Personas únicas: cuántas cuenta el sistema vs. cuántas hay de verdad.

YOLO se corre una sola vez por video y las cajas se guardan en caché (.npz, solo números);
después ByteTrack (el mismo de ultralytics) se reproduce con cualquier configuración en segundos.

Datos: https://motchallenge.net/data/MOT16.zip y MOT20.zip (descomprimir en ~/datasets-mot).

    D=~/datasets-mot
    ~/utopia-env/bin/python evaluar.py $D/MOT16/train/MOT16-{02,04,09} $D/MOT20/train/MOT20-0{1,2} --alto-min 0.2
"""
import argparse
import configparser
import os
import sys
import time

import numpy as np

if not hasattr(np, "asfarray"):      # motmetrics 1.4 todavía usa np.asfarray (quitado en NumPy 2)
    np.asfarray = lambda a, dtype=np.float64: np.asarray(a, dtype=dtype)

AQUI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, AQUI)
from vision import ContadorLinea  # noqa: E402

IGNORAR = {2, 7, 8, 12}      # persona en vehículo, persona estática, distractor, reflejo (MOT)
LINEAS = [("x", 0.3), ("x", 0.5), ("x", 0.7), ("y", 0.4), ("y", 0.6)]

# ------------------------------------------------------------------ configuraciones
def _yaml(ruta):
    import yaml
    with open(ruta) as f:
        return yaml.safe_load(f)


ORIGINAL_BT = dict(tracker_type="bytetrack", track_high_thresh=0.35, track_low_thresh=0.1,
                   new_track_thresh=0.45, track_buffer=60, match_thresh=0.8, fuse_score=True)
CONFIGS = {
    # la primera versión: conf 0.35 ANTES de ByteTrack (tiraba las detecciones débiles) y ByteTrack sin ajustar
    "original": dict(conf=0.35, bt=ORIGINAL_BT),
    # la de la app: bytetrack_utopia.yaml, ByteTrack recibe todo desde conf 0.1
    "actual": dict(conf=0.1, bt=_yaml(os.path.join(AQUI, "bytetrack_utopia.yaml"))),
}


def leer_seq(ruta):
    ini = configparser.ConfigParser()
    ini.read(os.path.join(ruta, "seqinfo.ini"))
    s = ini["Sequence"]
    info = {"nombre": s["name"], "fps": float(s["frameRate"]), "n": int(s["seqLength"]),
            "w": int(s["imWidth"]), "h": int(s["imHeight"]),
            "img": os.path.join(ruta, s.get("imDir", "img1")), "ext": s.get("imExt", ".jpg")}
    gt = np.loadtxt(os.path.join(ruta, "gt", "gt.txt"), delimiter=",", ndmin=2)
    info["gt"] = gt
    return info


def cachear(info, modelo, imgsz, paso, cache_dir):
    """Corre YOLO una vez (conf 0.05) y guarda las cajas por cuadro."""
    os.makedirs(cache_dir, exist_ok=True)
    nombre = "{}_{}_{}_p{}.npz".format(info["nombre"], os.path.basename(modelo).split(".")[0], imgsz, paso)
    ruta = os.path.join(cache_dir, nombre)
    if os.path.exists(ruta):
        z = np.load(ruta, allow_pickle=True)
        return list(z["frames"]), list(z["dets"]), float(z["ms"])
    import cv2
    from ultralytics import YOLO
    m = YOLO(modelo, task="pose")
    frames, dets, t_inf = [], [], 0.0
    for f in range(1, info["n"] + 1, paso):
        img = cv2.imread(os.path.join(info["img"], "{:06d}{}".format(f, info["ext"])))
        if img is None:
            continue
        t0 = time.time()
        r = m.predict(img, imgsz=imgsz, conf=0.05, classes=[0], verbose=False)[0]
        t_inf += time.time() - t0
        d = np.concatenate([r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy()[:, None]], 1) \
            if len(r.boxes) else np.zeros((0, 5), np.float32)
        frames.append(f)
        dets.append(d.astype(np.float32))
        del img
    ms = 1000 * t_inf / max(len(frames), 1)
    np.savez(ruta, frames=np.array(frames), dets=np.array(dets, dtype=object), ms=ms)
    return frames, dets, ms


def rastrear(info, frames, dets, cfg):
    """Reproduce ByteTrack (el mismo de ultralytics) sobre las cajas en caché."""
    from ultralytics.engine.results import Boxes
    from ultralytics.trackers.byte_tracker import BYTETracker
    from ultralytics.utils import IterableSimpleNamespace
    bt = BYTETracker(IterableSimpleNamespace(**cfg["bt"]))
    salida = {}
    for f, d in zip(frames, dets):
        d = d[d[:, 4] >= cfg["conf"]]
        data = np.concatenate([d, np.zeros((len(d), 1), np.float32)], 1)    # cls = 0 (persona)
        tr = bt.update(Boxes(data, (info["h"], info["w"])))
        salida[f] = [(int(r[4]), r[:4]) for r in tr]
    return salida


def contar(pistas, info, eje, pos, min_visto=3, margen=0.03, confirmar=3):
    """pistas: {frame: [(id, (cx, cy))]} normalizados → (entradas, salidas, únicos)."""
    c = ContadorLinea(pos=pos, eje=eje, min_visto=min_visto, margen=margen, confirmar=confirmar, max_perdido=int(3 * info["fps"]))
    ent = sal = 0
    for f in sorted(pistas):
        e, s, _ = c.actualizar(dict(pistas[f]))
        ent, sal = ent + e, sal + s
    return ent, sal, c.unicos


def evaluar(info, frames, hyp, alto_min=0.0, conteo=None):
    """alto_min: zona de interés. Solo se evalúa a quien mide al menos esa fracción del alto de la
    imagen (gente cerca de la pantalla); los más lejanos se tratan como zona "ignorar"."""
    import motmetrics as mm
    gt = info["gt"]
    acc = mm.MOTAccumulator(auto_id=True)
    W, H = float(info["w"]), float(info["h"])
    gt_pistas, hyp_pistas = {}, {}
    vis_ids = {}
    for f in frames:
        g = gt[gt[:, 0] == f]
        lejos = g[:, 5] / H < alto_min
        val = g[(g[:, 6] == 1) & (g[:, 7] == 1) & ~lejos]
        ign = g[np.isin(g[:, 7], list(IGNORAR)) | (g[:, 6] == 0) | lejos]
        h = hyp.get(f, [])
        hb = np.array([[b[0], b[1], b[2] - b[0], b[3] - b[1]] for _, b in h]).reshape(-1, 4)
        hid = [i for i, _ in h]
        # quitar hipótesis que caen sobre zonas "ignorar" (protocolo MOT)
        if len(ign) and len(hb):
            iou_ign = 1 - mm.distances.iou_matrix(ign[:, 2:6], hb, max_iou=0.5)
            iou_ign = np.nan_to_num(iou_ign, nan=0.0)
            libre = ~(iou_ign.max(0) >= 0.5)
            if len(val):
                d_val = np.nan_to_num(1 - mm.distances.iou_matrix(val[:, 2:6], hb, max_iou=0.5), nan=0.0)
                libre |= d_val.max(0) >= 0.5
            hb = hb[libre]
            hid = [i for i, k in zip(hid, libre) if k]
        dist = mm.distances.iou_matrix(val[:, 2:6], hb, max_iou=0.5)
        acc.update(val[:, 1].astype(int).tolist(), hid, dist)
        gt_pistas[f] = [(int(r[1]), ((r[2] + r[4] / 2) / W, (r[3] + r[5] / 2) / H)) for r in val if r[8] >= 0.3]
        for r in val:
            if r[8] >= 0.3:
                vis_ids[int(r[1])] = vis_ids.get(int(r[1]), 0) + 1
        hyp_pistas[f] = [(i, ((b[0] + b[2]) / 2 / W, (b[1] + b[3]) / 2 / H)) for i, b in h
                         if (b[3] - b[1]) / H >= alto_min]
    mh = mm.metrics.create()
    s = mh.compute(acc, metrics=["idf1", "mota", "num_switches", "precision", "recall"], name="x")
    res = {k: float(s[k].iloc[0]) for k in s.columns}
    # conteo por línea: varias líneas por video para tener muchos cruces
    err = tot = 0
    det_lineas = []
    for eje, pos in LINEAS:
        ge, gs, _ = contar(gt_pistas, info, eje, pos, min_visto=1, margen=0.0, confirmar=1)
        he, hs, _ = contar(hyp_pistas, info, eje, pos, **(conteo or {}))
        err += abs(he - ge) + abs(hs - gs)
        tot += ge + gs
        det_lineas.append((eje, pos, ge, gs, he, hs))
    res["cruces_gt"], res["err_cruces"] = tot, err
    res["unicos_gt"] = sum(1 for v in vis_ids.values() if v >= 3)
    res["unicos_sis"] = contar(hyp_pistas, info, "x", 0.5, **(conteo or {}))[2]
    res["lineas"] = det_lineas
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("seqs", nargs="+", help="carpetas de secuencias MOT (con seqinfo.ini, img1/, gt/)")
    ap.add_argument("--modelo", default=os.path.join(AQUI, "modelos", "yolo11n-pose-640.engine"))
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--paso", type=int, default=0,
                    help="usar 1 de cada N cuadros (0 = automático, ≈15 fps como la C920)")
    ap.add_argument("--configs", default="original,actual", help=",".join(CONFIGS))
    ap.add_argument("--cache", default=os.path.join(os.path.expanduser("~"), "datasets-mot", "cache"))
    ap.add_argument("--detalle", action="store_true", help="mostrar los cruces por línea")
    ap.add_argument("--alto-min", type=float, default=0.0,
                    help="zona de interés: evaluar solo a quien mide ≥ esta fracción del alto (0.2 ≈ a menos de 6 m)")
    args = ap.parse_args()

    nombres = args.configs.split(",")
    tot = {n: dict(idsw=0, cruces=0, faltan=0, sobran=0, uni=0, uni_gt=0, idf1=[]) for n in nombres}
    print("{:<10} {:<9} {:>6} {:>6} {:>6} {:>6} {:>8} {:>8} {:>7} {:>7} {:>9}".format(
        "video", "config", "IDF1", "IDsw", "prec", "recall", "cruces", "sistema", "faltan", "sobran", "únicos"))
    for ruta in args.seqs:
        info = leer_seq(ruta.rstrip("/"))
        paso = args.paso or max(1, int(round(info["fps"] / 15.0)))
        frames, dets, ms = cachear(info, args.modelo, args.imgsz, paso, args.cache)
        for n in nombres:
            r = evaluar(info, frames, rastrear(info, frames, dets, CONFIGS[n]), args.alto_min)
            ge = sum(x[2] + x[3] for x in r["lineas"])
            he = sum(x[4] + x[5] for x in r["lineas"])
            falt = sum(max(0, x[2] - x[4]) + max(0, x[3] - x[5]) for x in r["lineas"])
            sobr = sum(max(0, x[4] - x[2]) + max(0, x[5] - x[3]) for x in r["lineas"])
            t = tot[n]
            t["idsw"] += r["num_switches"]
            t["cruces"] += ge
            t["faltan"] += falt
            t["sobran"] += sobr
            t["uni"] += r["unicos_sis"]
            t["uni_gt"] += r["unicos_gt"]
            t["idf1"].append(r["idf1"])
            print("{:<10} {:<9} {:>6.1%} {:>6.0f} {:>6.1%} {:>6.1%} {:>8d} {:>8d} {:>7d} {:>7d} {:>4d}/{:<4d}".format(
                info["nombre"], n, r["idf1"], r["num_switches"], r["precision"], r["recall"], ge, he, falt, sobr,
                r["unicos_sis"], r["unicos_gt"]))
            if args.detalle:
                for eje, pos, a, b, c, d in r["lineas"]:
                    print("      línea {}={:.1f}: real +{} -{}  sistema +{} -{}".format(eje, pos, a, b, c, d))
        print("{:<10} YOLO {:.1f} ms/cuadro, {} cuadros (1 de cada {})".format("", ms, len(frames), paso))
    print("\nTOTAL (cruces de {} líneas por video)".format(len(LINEAS)))
    for n in nombres:
        t = tot[n]
        print("  {:<9} IDF1 medio {:.1%}  IDsw {:.0f}  cruces reales {}  faltan {}  sobran {}  error {:.1%}  "
              "únicos {}/{}".format(n, np.mean(t["idf1"]), t["idsw"], t["cruces"], t["faltan"], t["sobran"],
                                    (t["faltan"] + t["sobran"]) / max(t["cruces"], 1), t["uni"], t["uni_gt"]))


if __name__ == "__main__":
    main()
