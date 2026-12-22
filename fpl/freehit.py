"""Cuándo usar el Free Hit: problema de parada óptima.

Cada jornada hasta su vencimiento se compara lo que el Free Hit gana ESA jornada con lo que vale
seguir guardándolo (el valor esperado de la mejor jornada futura, con lo que pueda pasar hasta entonces).

Ganancia de una jornada = (mejor XI posible + capitán, con tu presupuesto) − (tu XI + capitán)
                          − aversión × (riesgo frente al campo del equipo Free Hit − el tuyo).

Lo que vale esperar se simula:
  - Lesiones y sanciones nuevas: cada titular cae con probabilidad `baja_semanal` por semana y sigue fuera
    con probabilidad `persistencia` la semana siguiente (medido en las proyecciones de 2026-27: 2.8 %
    de caídas fuertes a 1 semana, 4.8 % a 2 y 7.3 % a 3).
  - Las transferencias libres reparan bajas: el Free Hit solo vale como seguro cuando caen más titulares
    de los que puedes reemplazar.
  - Información nueva: las proyecciones cambian (desviación ≈ 0.32 pts por jugador a una semana) y el Free
    Hit, que elige entre todos, aprovecha esos cambios más que tu XI. Se cuenta solo una parte
    (`valor_info`), porque parte de esos cambios es ruido del modelo.
  - Credibilidad: en 2025-26 las diferencias proyectadas entre jornadas normales casi no predecían cuál
    resultaba mejor, así que la parte de la ganancia que NO viene del calendario se encoge hacia su promedio
    (`credibilidad`). La parte del calendario se cree entera.
  - Énfasis en cruces desiguales (`enfasis_calendario`): en 2026-27 la diferencia real de xG entre los dos
    equipos fue 1.22 veces la predicha (IC90 0.95–1.53, 120 partidos), así que para el Free Hit el efecto
    del rival y la localía se multiplica por ese factor.
El umbral de cada jornada sale de la inducción hacia atrás (Longstaff–Schwartz) sobre las simulaciones.
"""
import numpy as np
import pandas as pd

from .transferencias import MAX_POS, MIN_POS, RAZON_VARIANZA, elegir_capitan, mejor_xi

FORMACIONES = sorted({(d, m, f) for d in range(MIN_POS["DEF"], MAX_POS["DEF"] + 1)
                      for m in range(MIN_POS["MID"], MAX_POS["MID"] + 1)
                      for f in range(MIN_POS["FWD"], MAX_POS["FWD"] + 1) if d + m + f == 10})


def valor_xi(ids, xp, pos, eo_s, lam_cap):
    """XI + capitán (elegido con aversión al riesgo) y multiplicadores para el riesgo."""
    xi, _, _ = mejor_xi(xp, pos)
    cap, _, _ = elegir_capitan(xp, xi, ids, pos, eo_s, lam_cap)
    mult = np.zeros(len(ids))
    mult[xi] = 1
    mult[cap] = 2
    return float(xp[xi].sum() + xp[cap]), mult, cap


def riesgo(ids, mult, xp_todos, pos_todos, eo_todos):
    """Desviación típica de (tus puntos − los del campo) en una jornada."""
    var = xp_todos.clip(lower=0) * pos_todos.map(RAZON_VARIANZA).fillna(2.5)
    m = pd.Series(0.0, index=xp_todos.index)
    m.loc[ids] = mult
    return float(np.sqrt((((m - eo_todos) ** 2) * var).sum()))


def ganancia(matriz, jug, plantilla, fh_ids, k, eo, cfg, cal=None):
    """Ganancia del Free Hit en la columna k, bruta y ajustada por riesgo.

    cal: puntos que cada jugador gana o pierde por su rival y la localía (ya con el énfasis). Sirve para
    separar la parte de la ganancia que viene del calendario."""
    lam_cap = float(cfg["decision"].get("aversion_capitania", 0.0))
    lam = float(cfg["decision"].get("aversion_riesgo", 0.0))
    col = matriz.iloc[:, k]
    pos_todos = jug["pos"].reindex(matriz.index)
    eo_todos = eo.reindex(matriz.index).fillna(0.0)
    r = {}
    for nombre, ids in (("tu", list(plantilla)), ("fh", list(fh_ids))):
        xp = col.reindex(ids).fillna(0.0).values
        pos = [jug.at[i, "pos"] for i in ids]
        v, mult, cap = valor_xi(ids, xp, pos, eo, lam_cap)
        r[nombre] = {"valor": v, "riesgo": riesgo(ids, mult, col, pos_todos, eo_todos), "capitan": int(ids[cap]),
                     "titulares": [int(ids[i]) for i in range(len(ids)) if mult[i] > 0],
                     "cal": float((cal.iloc[:, k].reindex(ids).fillna(0.0).values * mult).sum()) if cal is not None else 0.0}
    bruta = r["fh"]["valor"] - r["tu"]["valor"]
    return {"bruta": bruta, "ajustada": bruta - lam * (r["fh"]["riesgo"] - r["tu"]["riesgo"]),
            "calendario": r["fh"]["cal"] - r["tu"]["cal"],
            "valor_tu": r["tu"]["valor"], "valor_fh": r["fh"]["valor"],
            "riesgo_tu": r["tu"]["riesgo"], "riesgo_fh": r["fh"]["riesgo"], "capitan_fh": r["fh"]["capitan"],
            "titulares_fh": r["fh"]["titulares"]}


def _xi_vec(M, idx):
    """Mejor XI + capitán para muchas simulaciones a la vez (M: N × 15)."""
    cs = {p: np.cumsum(-np.sort(-M[:, idx[p]], axis=1), axis=1) for p in idx}
    best = np.full(M.shape[0], -np.inf)
    for d, m, f in FORMACIONES:
        if d > cs["DEF"].shape[1] or m > cs["MID"].shape[1] or f > cs["FWD"].shape[1]:
            continue
        best = np.maximum(best, cs["GKP"][:, 0] + cs["DEF"][:, d - 1] + cs["MID"][:, m - 1] + cs["FWD"][:, f - 1])
    return best + M.max(axis=1)


def parada(gws, gan, semanas, M, pos, ft_ahora, cfg, semilla=11, gan_cal=None):
    """Política óptima de uso entre las jornadas `gws` (la última es obligatoria).

    gan: ganancia ajustada de cada jornada con la información de hoy. semanas: semanas hasta cada deadline.
    M: proyección de tus 15 en esas jornadas (15 × len(gws)). Devuelve umbral, probabilidad de uso y
    valor esperado de cada jornada, y el valor de la política."""
    c = cfg.get("chips", {})
    N = int(c.get("fh_simulaciones", 40000))
    h = float(c.get("fh_baja_semanal", 0.025))
    persist = float(c.get("fh_persistencia", 0.6))
    info = float(c.get("fh_valor_info", 0.5))
    cred = float(c.get("fh_credibilidad", 0.5))
    rng = np.random.default_rng(semilla)
    n = len(gws)
    # La parte que viene del calendario (rivales y localía) se cree entera: la fuerza de los cruces se
    # predice bien (pendiente ≈ 1.0–1.2 en 2026-27). Solo se encoge hacia el promedio el resto (forma, minutos).
    cal_g = list(gan_cal) if gan_cal is not None else [0.0] * len(gan)
    resto = [g - c for g, c in zip(gan, cal_g)]
    mu = float(np.mean(resto))
    base = [c + mu + cred * (r - mu) for c, r in zip(cal_g, resto)]
    pos = np.asarray(pos)
    idx = {p: np.where(pos == p)[0] for p in ("GKP", "DEF", "MID", "FWD")}
    out = np.zeros((N, 15), bool)
    ft = np.full(N, int(ft_ahora))
    z = rng.normal(size=(N, 15))
    G, nout, fts = [], [], []
    previo = 0.0
    for k in range(n):
        sem = max(semanas[k], 0.05)
        dk = max(sem - previo, 0.0)
        previo = sem
        nuevo = (~out) & (rng.random((N, 15)) < 1 - (1 - h) ** dk)
        sigue = out & (rng.random((N, 15)) < persist ** dk)
        out = nuevo | sigue
        if k > 0:
            ft = np.minimum(ft + 1, 5)
        perdida = np.where(out, M[:, k][None, :], 0.0)
        filas = np.arange(N)
        for _ in range(3):  # las libres reparan primero las bajas que más pesan
            j = perdida.argmax(axis=1)
            puede = (ft > 0) & (perdida[filas, j] > 2.5)
            out[filas[puede], j[puede]] = False
            perdida[filas[puede], j[puede]] = 0.0
            ft = ft - puede
        sd = 0.32 * np.sqrt(sem) if sem <= 1 else 0.32 + 0.08 * (sem - 1)
        X = (M[:, k][None, :] + sd * z).clip(min=0)
        X = np.where(out, X * 0.1, X)
        tu = _xi_vec(X, idx) - _xi_vec(M[None, :, k], idx)[0]
        fh = rng.normal(0.87 * sem * info, (0.5 + 0.35 * sem) * np.sqrt(info), N)
        G.append(base[k] + fh - tu)
        nout.append(out.sum(axis=1))
        fts.append(ft.copy())
    V = G[-1].copy()
    umbral = [None] * n
    usa = [None] * n
    usa[-1] = np.ones(N, bool)
    for k in range(n - 2, -1, -1):
        A = np.column_stack([np.ones(N), G[k], nout[k], fts[k], np.minimum(nout[k], 3) * fts[k]])
        beta, *_ = np.linalg.lstsq(A, V, rcond=None)
        cont = A @ beta
        usa[k] = G[k] >= cont
        V = np.where(usa[k], G[k], V)
        # Lo que vale seguir guardándolo (mediana en los escenarios sin bajas nuevas sin reparar)
        sin = nout[k] == 0
        umbral[k] = float(np.median(cont[sin] if sin.any() else cont))
    libre = np.ones(N, bool)
    filas = []
    for k in range(n):
        p = libre & usa[k]
        filas.append({"gw": int(gws[k]), "ganancia": round(gan[k], 2), "ganancia_creible": round(base[k], 2),
                      "calendario": round(cal_g[k], 2),
                      "umbral": None if umbral[k] is None else round(umbral[k], 2),
                      "prob": round(float(p.mean()), 3), "esperada": round(float(G[k].mean()), 2),
                      "semanas": round(semanas[k], 2)})
        libre &= ~p
    return {"semanas": filas, "optimo": round(float(V.mean()), 2),
            "parametros": {"baja_semanal": h, "persistencia": persist, "valor_info": info, "credibilidad": cred,
                           "enfasis_calendario": float(c.get("fh_enfasis_calendario", 1.0)),
                           "simulaciones": N}}
