import json
import os
import sqlite3
import cv2
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
import pipeline

BASE = os.path.dirname(os.path.abspath(__file__))
DATA = os.getenv("DATA_DIR", os.path.join(BASE, "data"))
os.makedirs(f"{DATA}/img", exist_ok=True)
app = FastAPI(title="Cash Reader", docs_url="/docs")


def db():
    c = sqlite3.connect(f"{DATA}/cash.db")
    c.row_factory = sqlite3.Row
    return c


with db() as c:
    c.execute("""create table if not exists scans(id integer primary key autoincrement,
        ts text default (datetime('now')), side text, ok integer, denomination text,
        risk text, result text)""")


@app.post("/api/scan")
def scan(file: UploadFile = File(...), side: str = Form("front")):
    img = cv2.imdecode(np.frombuffer(file.file.read(), np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise HTTPException(400, "Could not read image")
    res, crop = pipeline.analyze(img, side)
    with db() as c:
        cur = c.execute("insert into scans(side,ok,denomination,risk,result) values(?,?,?,?,?)",
                        (side, int(res["success"]), res["denomination"], res["counterfeit_risk"], json.dumps(res)))
        res["id"] = cur.lastrowid
    cv2.imwrite(f"{DATA}/img/{res['id']}.jpg", crop)
    return res


@app.get("/api/history")
def history(q: str = "", limit: int = 100):
    with db() as c:
        rows = c.execute("select * from scans order by id desc limit ?", (limit,)).fetchall()
    out = []
    for r in rows:
        d = json.loads(r["result"]); d["id"] = r["id"]; d["ts"] = r["ts"]
        if q.lower() in json.dumps(d).lower():
            out.append(d)
    return out


@app.get("/api/stats")
def stats():
    with db() as c:
        total = c.execute("select count(*) from scans").fetchone()[0]
        ok = c.execute("select count(*) from scans where ok=1").fetchone()[0]
        alerts = c.execute("select count(*) from scans where risk='HIGH'").fetchone()[0]
        common = c.execute("select denomination,count(*) n from scans where denomination is not null "
                           "group by denomination order by n desc limit 1").fetchone()
        daily = c.execute("select date(ts) d,count(*) n from scans where ts>=datetime('now','-6 days') "
                          "group by d order by d").fetchall()
    return {"total": total, "successful": ok, "alerts": alerts,
            "common": common["denomination"] if common else None,
            "daily": [{"day": r["d"], "n": r["n"]} for r in daily]}


@app.delete("/api/history/{sid}")
def delete(sid: int):
    with db() as c:
        c.execute("delete from scans where id=?", (sid,))
    try:
        os.remove(f"{DATA}/img/{sid}.jpg")
    except FileNotFoundError:
        pass
    return {"deleted": sid}


@app.get("/api/image/{sid}")
def image(sid: int):
    p = f"{DATA}/img/{sid}.jpg"
    if not os.path.exists(p):
        raise HTTPException(404)
    return FileResponse(p)


app.mount("/", StaticFiles(directory=os.path.join(BASE, "static"), html=True), name="static")


if __name__ == "__main__":
    import uvicorn
    print("Open http://localhost:8000")
    uvicorn.run(app, host="0.0.0.0", port=8000)
