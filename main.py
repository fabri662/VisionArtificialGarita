"""Garita API v3 (liviana, sin torch): vehículo (tipo, color) + placa, usando varias fotos.
Pensada para correr en 512 MB de RAM (Render free)."""
import gc
import re
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
from fastapi import FastAPI, HTTPException, UploadFile
from fast_alpr import ALPR

cv2.setNumThreads(1)

BASE = Path(__file__).parent
app = FastAPI(title="Garita API")

# Detector de vehículos YOLOv8n exportado a ONNX (~12 MB), ejecutado con OpenCV.
net = cv2.dnn.readNetFromONNX(str(BASE / "yolov8n.onnx"))

# Detector + OCR de placas ya entrenados (ONNX, pocos MB). Umbral bajo para fotos borrosas.
alpr = ALPR(
    detector_model="yolo-v9-t-384-license-plate-end2end",
    ocr_model="cct-xs-v1-global-model",
    detector_conf_thresh=0.15,
)

TIPOS = {1: "Bicicleta", 2: "Auto", 3: "Moto", 5: "Bus", 7: "Camión/Camioneta"}
PATRON = re.compile(r"\d{3,4}[A-Z]{3}")  # Bolivia: 1234ABC. Cambia según tu país.
A_NUM = {"O": "0", "Q": "0", "I": "1", "L": "1", "B": "8", "S": "5", "Z": "2", "G": "6"}
A_LET = {"0": "O", "1": "I", "8": "B", "5": "S", "2": "Z", "6": "G"}

MAX_FOTOS = 4
LADO_MAX = 1000  # px: limita la memoria usada por cada foto


def corregir(texto: str):
    """Corrige confusiones típicas (0/O, 1/I, 8/B...) y valida el formato."""
    t = re.sub(r"[^A-Z0-9]", "", texto.upper())
    for n in (4, 3):
        for ini in range(len(t) - (n + 3) + 1):
            parte = t[ini:ini + n + 3]
            nums = "".join(A_NUM.get(c, c) for c in parte[:n])
            lets = "".join(A_LET.get(c, c) for c in parte[n:])
            cambios_n = sum(a != b for a, b in zip(parte[:n], nums))
            cambios_l = sum(a != b for a, b in zip(parte[n:], lets))
            tope = 1 if n == 4 else 0
            if cambios_n <= tope and cambios_l <= tope and PATRON.fullmatch(nums + lets):
                return nums + lets
    return None


def _crudo(t):
    t = re.sub(r"[^A-Z0-9]", "", t.upper())
    return t if 5 <= len(t) <= 8 and any(c.isdigit() for c in t) and any(c.isalpha() for c in t) else None


def limitar(img, lado=LADO_MAX):
    h, w = img.shape[:2]
    m = max(h, w)
    if m > lado:
        f = lado / m
        img = cv2.resize(img, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
    return img


def nitidez(img):
    """Realce suave para fotos borrosas."""
    desen = cv2.GaussianBlur(img, (0, 0), 2.0)
    return cv2.addWeighted(img, 1.6, desen, -0.6, 0)


def _conf(c):
    if c is None:
        return 0.0
    try:
        return float(np.mean(c))
    except Exception:
        return 0.0


def leer_placa(img, crop):
    """Devuelve (placa, confianza 0-1, sugerencia). De lo barato a lo pesado, con parada temprana."""
    cand, parciales = defaultdict(float), defaultdict(float)

    def probar(src, factores):
        for f in factores:
            im = src if f == 1.0 else cv2.resize(
                src, None, fx=f, fy=f, interpolation=cv2.INTER_CUBIC if f > 1 else cv2.INTER_AREA)
            if max(im.shape[:2]) > 1600:
                continue
            try:
                resultados = alpr.predict(im)
            except Exception:
                continue
            for r in resultados:
                if r.ocr is None or not r.ocr.text:
                    continue
                c = _conf(r.ocr.confidence)
                p = corregir(r.ocr.text)
                if p:
                    cand[p] += c
                else:
                    cr = _crudo(r.ocr.text)
                    if cr:
                        parciales[cr] += c
            if cand and max(cand.values()) >= 0.8:
                return True
        return False

    fuentes = [img] if crop is img else [crop, img]
    listo = False
    for src in fuentes:
        if src.size and probar(src, (1.0, 1.5)):
            listo = True
            break
    if not listo and not cand:
        base = crop if crop.size else img
        probar(nitidez(base), (1.0, 2.0))
    if cand:
        p = max(cand, key=cand.get)
        return p, min(cand[p], 1.0), None
    return None, 0.0, (max(parciales, key=parciales.get) if parciales else None)


def detectar_vehiculo(img):
    """Devuelve (recorte, tipo, confianza) usando YOLOv8n ONNX con OpenCV."""
    h, w = img.shape[:2]
    net.setInput(cv2.dnn.blobFromImage(img, 1 / 255, (640, 640), swapRB=True, crop=False))
    out = net.forward()[0].T  # (8400, 84)
    cls, conf = out[:, 4:].argmax(1), out[:, 4:].max(1)
    ok = np.isin(cls, list(TIPOS)) & (conf > 0.25)
    if not ok.any():
        return img, "Desconocido", 0.0
    b, cls, conf = out[ok, :4], cls[ok], conf[ok]
    cajas = [[int((x - bw / 2) * w / 640), int((y - bh / 2) * h / 640),
              int(bw * w / 640), int(bh * h / 640)] for x, y, bw, bh in b]
    idx = cv2.dnn.NMSBoxes(cajas, conf.tolist(), 0.25, 0.45)
    if len(idx) == 0:
        return img, "Desconocido", 0.0
    i = max(np.array(idx).flatten(), key=lambda k: cajas[k][2] * cajas[k][3])
    x, y, cw, ch = cajas[i]
    x, y = max(x, 0), max(y, 0)
    crop = img[y:y + ch, x:x + cw]
    if crop.size == 0:
        return img, "Desconocido", 0.0
    return crop, TIPOS[int(cls[i])], float(conf[i])


def nombre_color(h, s, v):
    if v < 60:
        return "Negro"
    if s < 45:
        return "Blanco" if v > 190 else "Gris/Plateado" if v > 110 else "Gris oscuro"
    if h < 8 or h >= 170:
        return "Rojo"
    if h < 20:
        return "Marrón" if v < 140 else "Naranja"
    if h < 35:
        return "Beige" if s < 90 else "Amarillo"
    if h < 85:
        return "Verde"
    if h < 130:
        return "Azul"
    return "Morado"


def color_dominante(img):
    """Color de la carrocería: balance de blancos con los reflejos + 3 grupos de color."""
    h, w = img.shape[:2]
    zona = img[int(h * 0.25):int(h * 0.92), int(w * 0.10):int(w * 0.90)]
    if zona.size == 0:
        zona = img
    zona = cv2.resize(zona, (48, 48), interpolation=cv2.INTER_AREA).astype(np.float32)
    px = zona.reshape(-1, 3)
    brillo = px.sum(axis=1)
    claros = px[brillo >= np.percentile(brillo, 95)].mean(axis=0)
    k = np.clip(claros.mean() / np.maximum(claros, 1), 0.7, 1.4)
    px = px * k
    v95 = max(float(np.percentile(px.max(axis=1), 95)), 1.0)
    px = np.clip(px * min(1.2, 230.0 / v95), 0, 255).astype(np.float32)
    cv2.setRNGSeed(0)
    _, etiquetas, centros = cv2.kmeans(
        px, 3, None, (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 1.0), 3, cv2.KMEANS_PP_CENTERS)
    cuenta = np.bincount(etiquetas.ravel(), minlength=3) / len(px)
    hsv = [cv2.cvtColor(np.uint8([[c]]), cv2.COLOR_BGR2HSV)[0, 0] for c in centros]
    oscuro = [int(x[2]) < 60 for x in hsv]
    if sum(c for c, o in zip(cuenta, oscuro) if o) >= 0.55:
        return "Negro"
    validos = [i for i in np.argsort(-cuenta) if not oscuro[i] and cuenta[i] >= 0.15]
    i = validos[0] if validos else int(np.argmax(cuenta))
    return nombre_color(*map(int, hsv[i]))


def analizar(img):
    img = limitar(img)
    crop, tipo, tconf = detectar_vehiculo(img)
    placa, pconf, sug = leer_placa(img, crop)
    color = color_dominante(crop) if tipo != "Desconocido" else ""
    return {"placa": placa, "pconf": pconf, "sug": sug, "tipo": tipo, "tconf": tconf, "color": color}


def votar(pares):
    """[(valor, peso)] -> (ganador, fracción de votos, peso promedio del ganador)."""
    t, n = defaultdict(float), defaultdict(int)
    for v, p in pares:
        if v:
            t[v] += max(p, 0.01)
            n[v] += 1
    if not t:
        return None, 0.0, 0.0
    v = max(t, key=t.get)
    return v, t[v] / sum(t.values()), t[v] / n[v]


def agregar(rs):
    placa, _, pc = votar([(r["placa"], r["pconf"]) for r in rs])
    tipo, _, tc = votar([(r["tipo"], r["tconf"]) for r in rs if r["tipo"] != "Desconocido"])
    color, _, _ = votar([(r["color"], r["tconf"]) for r in rs])
    return {
        "placa": placa, "placa_conf": round(min(pc, 1.0), 3),
        "tipo": tipo or "Desconocido", "tipo_conf": round(tc, 3),
        "color": color or "",
        "modelo": "Desconocido", "confianza": 0.0,
        "sugerencia": next((r["sug"] for r in rs if r["sug"]), None),
        "fotos": len(rs), "legibles": sum(1 for r in rs if r["placa"]),
    }


@app.get("/health")
def health():
    return {"ok": True}


@app.post("/reconocer")
def reconocer(files: list[UploadFile]):
    resultados = []
    for f in files[:MAX_FOTOS]:
        img = cv2.imdecode(np.frombuffer(f.file.read(), np.uint8), cv2.IMREAD_COLOR)
        if img is not None:
            resultados.append(analizar(img))
            del img
            gc.collect()
    if not resultados:
        raise HTTPException(400, "Imagen no válida")
    return agregar(resultados)
