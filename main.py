# app/main.py
import os
import json
import numpy as np

from fastapi import FastAPI, Request, Form
from fastapi.responses import HTMLResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from .db import Base, engine, SessionLocal
from . import crud
from .solver import solve_pso, constraints_values


# Crear tablas
Base.metadata.create_all(bind=engine)

app = FastAPI(title="CSTR Optimizer (PSO)")

# Paths robustos (para que no truene lo de /static y /templates)
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

app.mount("/static", StaticFiles(directory=os.path.join(BASE_DIR, "static")), name="static")
templates = Jinja2Templates(directory=os.path.join(BASE_DIR, "templates"))


@app.get("/", response_class=HTMLResponse)
def index(request: Request):
    return templates.TemplateResponse("index.html", {"request": request})


@app.get("/run", response_class=HTMLResponse)
def run_page(request: Request):
    # default para x0
    x0_default = "1,1,1,1,1,1,1,1"
    return templates.TemplateResponse(
        "run.html",
        {"request": request, "x0_default": x0_default}
    )


@app.post("/run")
def run_solver(
    x0: str = Form(""),
    maxiter: int = Form(200),
    n_particles: int = Form(40),
    w: float = Form(0.72),
    c1: float = Form(1.49),
    c2: float = Form(1.49),
    lam: float = Form(2000.0),
    seed: int = Form(42),
):
    # parse x0 "a,b,c..."
    x0_list = [float(v.strip()) for v in x0.split(",") if v.strip()]

    data = solve_pso(
        x0=x0_list if x0_list else None,
        n_particles=int(n_particles),
        iters=int(maxiter),
        w=float(w),
        c1=float(c1),
        c2=float(c2),
        lam=float(lam),
        seed=int(seed),
    )

    db = SessionLocal()
    try:
        run = crud.create_run(db, data, method="PSO")
    finally:
        db.close()

    return RedirectResponse(url=f"/history/{run.id}", status_code=303)


@app.get("/history", response_class=HTMLResponse)
def history(request: Request):
    db = SessionLocal()
    try:
        runs = crud.list_runs(db, limit=100)
        parsed = []
        for r in runs:
            x = json.loads(r.x_json or "[]")
            parsed.append({"run": r, "x": x})
    finally:
        db.close()

    return templates.TemplateResponse("history.html", {"request": request, "runs": parsed})


@app.get("/history/{run_id}", response_class=HTMLResponse)
def history_detail(request: Request, run_id: int):
    db = SessionLocal()
    try:
        r = crud.get_run(db, run_id)
        if not r:
            return HTMLResponse("No existe esa corrida", status_code=404)
        x = json.loads(r.x_json or "[]")
    finally:
        db.close()

    # calcular restricciones g1..g4 (g_i(x) <= 0 cumple)
    g = []
    status = []
    if len(x) == 8:
        g = constraints_values(np.array(x, dtype=float)).tolist()
        status = ["OK" if gi <= 1e-6 else "VIOLA" for gi in g]

    return templates.TemplateResponse(
        "detail.html",
        {"request": request, "run": r, "x": x, "g": g, "g_status": status}
    )
