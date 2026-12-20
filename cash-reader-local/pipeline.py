import re
import threading

import cv2
import numpy as np
from paddleocr import PaddleOCR

DISTRICTS = {"A": "Boston", "B": "New York", "C": "Philadelphia", "D": "Cleveland",
             "E": "Richmond", "F": "Atlanta", "G": "Chicago", "H": "St. Louis",
             "I": "Minneapolis", "J": "Kansas City", "K": "Dallas", "L": "San Francisco"}
LETTERS = "ABCDEFGHIJKL"
WORDS = [("TWENTY", 20), ("FIFTY", 50), ("TEN", 10), ("FIVE", 5), ("TWO", 2), ("ONE", 1)]
_ocr = None
_ocr_lock = threading.Lock()


def ocr():
    global _ocr
    if _ocr is not None:
        return _ocr
    with _ocr_lock:
        if _ocr is None:
            try:
                _ocr = PaddleOCR(use_angle_cls=True, lang="en", show_log=False)
            except Exception:
                _ocr = None
                raise
    return _ocr


def _order(p):
    s, d = p.sum(1), np.diff(p, axis=1).ravel()
    return np.array([p[np.argmin(s)], p[np.argmin(d)], p[np.argmax(s)], p[np.argmax(d)]], "float32")


def crop_bill(img):
    """Find the bill, fix rotation + perspective, return 1200x510 landscape image."""
    h, w = img.shape[:2]
    sc = min(1.0, 800 / max(h, w))
    small = cv2.resize(img, None, fx=sc, fy=sc) if sc < 1 else img
    g = cv2.GaussianBlur(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY), (5, 5), 0)
    e = cv2.dilate(cv2.Canny(g, 40, 120), np.ones((5, 5), np.uint8), iterations=2)
    cs, _ = cv2.findContours(e, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    pts = None
    if cs:
        c = max(cs, key=cv2.contourArea)
        area = cv2.contourArea(c)
        if 0.12 * small.shape[0] * small.shape[1] < area < 0.995 * small.shape[0] * small.shape[1]:
            ap = cv2.approxPolyDP(c, 0.02 * cv2.arcLength(c, True), True)
            pts = ap.reshape(4, 2) if len(ap) == 4 else cv2.boxPoints(cv2.minAreaRect(c))
    if pts is None:  # bill fills the frame (guide-box capture)
        out = img if w >= h else cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)
        return cv2.resize(out, (1200, 510))
    pts = _order(np.array(pts, "float32")) / sc
    if np.linalg.norm(pts[1] - pts[2]) > np.linalg.norm(pts[0] - pts[1]):
        pts = np.roll(pts, -1, axis=0)
    dst = np.array([[0, 0], [1199, 0], [1199, 509], [0, 509]], "float32")
    return cv2.warpPerspective(img, cv2.getPerspectiveTransform(pts, dst), (1200, 510))


def read_text(img):
    res = ocr().ocr(img, cls=True)
    out = []
    for line in (res[0] or []) if res else []:
        box, (t, c) = line
        out.append((t.strip().upper(), float(c), float(np.mean([p[0] for p in box])) / img.shape[1]))
    return out


def parse(tokens):
    clean = [re.sub(r"[^A-Z0-9*]", "", t.upper()) for t, _, _ in tokens]
    compact = "".join(clean)
    raw = " ".join(clean)
    serial = None
    pat = re.compile(r"([A-L])([A-Z])?(\d{8})([A-Z*])")
    for s in clean + [compact, raw]:
        m = pat.search(s)
        if m:
            serial = m.group(0)
            break

    series = None
    for text in [raw, compact, *clean]:
        m = re.search(r"(?:SERIES\s*)?(19[3-9]\d|20[0-3]\d)[A-G]?", text, re.I)
        if m:
            series = m.group(0).replace("SERIES", "").strip()
            break
    if not series:
        series = next((s for s in clean if re.fullmatch(r"(19[3-9]\d|20[0-3]\d)[A-G]?", s)), None)

    letter = serial[0] if serial else None
    num = LETTERS.index(letter) + 1 if letter else None
    fed_match = (str(num) in clean) if num else None
    txt = " ".join(t for t, _, _ in tokens).upper()
    compact_txt = re.sub(r"[^A-Z0-9]", "", txt)
    votes = {}

    denomination_map = {
        "ONEHUNDRED": 100, "TWOHUNDRED": 200, "FIVEHUNDRED": 500,
        "HUNDRED": 100, "FIFTY": 50, "TWENTY": 20, "TEN": 10,
        "FIVE": 5, "TWO": 2, "ONE": 1,
    }
    for label, value in denomination_map.items():
        if label in compact_txt or re.search(rf"\b{label}\b", txt):
            votes[value] = votes.get(value, 0) + 3

    # Real OCR often glues words and units together without spaces.
    for label, value in {
        "TWENTYDOLLARS": 20, "FIFTYDOLLARS": 50, "TENDOLLARS": 10,
        "FIVEDOLLARS": 5, "TWODOLLARS": 2, "ONEDOLLAR": 1, "ONEHUNDRED": 100,
    }.items():
        if label in compact_txt:
            votes[value] = votes.get(value, 0) + 4

    for s in clean:
        if s in {"1", "2", "5", "10", "20", "50", "100"}:
            votes[int(s)] = votes.get(int(s), 0) + 1

    # Favor a denomination only when it appears as a bill value, not as part of a serial/year.
    if not votes:
        for s in clean:
            if s in {"ONE", "TWO", "FIVE", "TEN", "TWENTY", "FIFTY", "HUNDRED"}:
                votes[denomination_map[s]] = votes.get(denomination_map[s], 0) + 1

    den, conf = None, 0.0
    if votes:
        den = max(votes, key=votes.get)
        avg = sum(c for _, c, _ in tokens) / len(tokens) if tokens else 0.0
        conf = round(votes[den] / sum(votes.values()) * avg, 3) if sum(votes.values()) else 0.0
    return dict(serial=serial, series=series, letter=letter, num=num, fed_match=fed_match,
                denom=den, conf=conf)


def condition(img):
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype("float32")
    low = cv2.GaussianBlur(g, (0, 0), 15)
    dev = np.abs(low - np.median(low))
    stain = float((dev > 30).mean())
    score = int(max(0, min(100, 100 - 150 * stain - 0.3 * max(0, float(low.std()) - 12))))
    grade = ("Excellent" if score >= 90 else "Very Good" if score >= 75 else
             "Good" if score >= 55 else "Fair" if score >= 35 else "Poor")
    return grade, score


def analyze(img, side="front"):
    crop = crop_bill(img)
    toks = read_text(crop)
    if not toks:
        toks = read_text(cv2.rotate(crop, cv2.ROTATE_180))
    else:
        rot = read_text(cv2.rotate(crop, cv2.ROTATE_180))
        if parse(rot)["conf"] > parse(toks)["conf"] or (parse(rot)["serial"] and not parse(toks)["serial"]):
            toks = rot
    p = parse(toks) if toks else dict(serial=None, series=None, letter=None, num=None,
                                      fed_match=None, denom=None, conf=0.0)
    grade, score = condition(crop)
    front = side == "front"
    serial_ok = bool(p["serial"])
    risk = 0.0
    if front:
        risk += 0 if serial_ok else 0.35
        risk += 0 if p["series"] else 0.1
        risk += 0.25 if p["fed_match"] is False else 0
    risk += 0.2 if p["conf"] < 0.5 else 0
    risk = round(min(risk, 1.0), 2)
    ok = p["denom"] is not None and (serial_ok or not front)
    res = {
        "success": ok,
        "side": side,
        "denomination": f"${p['denom']}" if p["denom"] else None,
        "serial_number": p["serial"],
        "series": p["series"],
        "fed_letter": p["letter"],
        "fed_number": p["num"],
        "district": DISTRICTS.get(p["letter"]),
        "serial_match": serial_ok if front else None,
        "fed_match": p["fed_match"],
        "condition": grade,
        "condition_score": score,
        "counterfeit_risk": "LOW" if risk < 0.25 else "MEDIUM" if risk < 0.5 else "HIGH",
        "risk_score": risk,
        "confidence": p["conf"],
    }
    return res, crop
