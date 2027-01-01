"""Proyección de puntos esperados (xPts) por jugador y por jornada futura.

Piezas:
  minutos   -> probabilidad de ser titular, de jugar 60+, minutos esperados
  ataque    -> xG y xA por 90 recientes (pesos que decaen), anclados al promedio de la posición
  defensa   -> probabilidad de portería a cero, goles en contra, contribución defensiva, atajadas
  rivales   -> fuerza de ataque/defensa de cada equipo y ventaja de local, partido a partido
"""
import re

import numpy as np
import pandas as pd

MESES = {m: i for i, m in enumerate(
    ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"], 1)}


# ---------------------------------------------------------------- utilidades

def pesos(gw, gw_ref, vida_media):
    return np.power(0.5, (gw_ref - gw) / float(vida_media))


def _poisson_pmf(lam, nmax=25):
    lam = np.asarray(lam, dtype=float)[..., None]
    k = np.arange(nmax + 1)
    logf = np.cumsum(np.log(np.maximum(k, 1)))
    return np.exp(k * np.log(np.maximum(lam, 1e-12)) - lam - logf)


def esperanza_piso(lam, div):
    """E[floor(X/div)] con X ~ Poisson(lam). Sirve para atajadas (div 3) y goles en contra (div 2)."""
    pmf = _poisson_pmf(lam)
    k = np.arange(pmf.shape[-1])
    return (pmf * np.floor(k / div)).sum(axis=-1)


def encoger(suma_x, suma_min, prior_90, k):
    """Tasa por 90 encogida: (Σx + k·prior/90) / (Σmin + k) · 90."""
    return 90.0 * (suma_x + k * prior_90 / 90.0) / (suma_min + k)


# ---------------------------------------------------------------- minutos

def modelo_minutos(t, cfg):
    g = t["jug_gw"].copy()
    gw_ref = g["gw"].max()
    vm = cfg["forma"].get("vida_media_minutos") or cfg["forma"]["vida_media_jugador"]
    # Jornadas anteriores al primer partido de la temporada (fichaje tardío o lesión al inicio): no cuentan
    # como "no fue titular", porque no reflejan una decisión del entrenador.
    if cfg["forma"].get("ignorar_ausencias_iniciales", False):
        primera = g[g["minutos"] > 0].groupby("element")["gw"].min()
        g = g[g["gw"] >= g["element"].map(primera).fillna(10 ** 6)].copy()
    g["w"] = pesos(g["gw"], gw_ref, vm)
    n = g["n_part"].clip(lower=1)
    g["tit_pp"] = (g["titular"] / n).clip(upper=1)
    g["min_pp"] = g["minutos"] / n
    g["entro_suplente"] = ((g["minutos"] > 0) & (g["titular"] == 0)).astype(float)
    g["es_tit"] = (g["titular"] > 0).astype(float)
    g["tit60"] = ((g["titular"] > 0) & (g["min_pp"] >= 60)).astype(float)

    def agg(d):
        w = d["w"]
        sw = w.sum()
        wt = (w * d["es_tit"]).sum()
        wn = (w * (1 - d["es_tit"])).sum()
        return pd.Series({
            "p_tit": ((w * d["tit_pp"]).sum() + 0.5 * 0.15) / (sw + 0.5),
            "min_tit": ((w * d["es_tit"] * d["min_pp"]).sum() + 2 * 78) / (wt + 2),
            "p60_tit": ((w * d["tit60"]).sum() + 2 * 0.8) / (wt + 2),
            "p_sup": ((w * d["entro_suplente"]).sum() + 1 * 0.25) / (wn + 1),
            "min_sup": (d.loc[d["entro_suplente"] > 0, "min_pp"].mean()
                        if d["entro_suplente"].sum() else 18.0),
            "min_total": d["minutos"].sum(),
            "gw_jugadas": (d["minutos"] > 0).sum(),
        })

    m = g.groupby("element").apply(agg, include_groups=False)
    # Los titulares intermitentes empiezan más de lo que sugiere su historial ponderado (ausencias por lesión o
    # rotación puntual cuentan como "no titular"): p' = p + a·p·(1 − p), que corrige el medio y deja los extremos.
    a = float(cfg["forma"].get("realce_titular", 0.0))
    if a:
        m["p_tit"] = (m["p_tit"] + a * m["p_tit"] * (1 - m["p_tit"])).clip(0, 1)
    m["min_sup"] = m["min_sup"].clip(5, 35).fillna(18.0)
    m["min_tit"] = m["min_tit"].clip(30, 90)
    return m



def titulares_normalizados(t, cfg, base, disp, gws, fijos=()):
    """Probabilidad de ser titular por jugador y jornada, ajustada para que en cada equipo y posición los
    titulares esperados sumen lo que ese equipo suele alinear (p. ej. 4 defensas).

    Sin esto los minutos de un lesionado desaparecen en vez de pasar a su reemplazo, y los equipos quedaban
    con ~855 minutos proyectados por partido frente a ~985 reales. El faltante se reparte en proporción a
    p·(1−p): recibe más quien está en la frontera de la titularidad, casi nada quien nunca juega o ya es fijo."""
    fm = cfg["forma"]
    pmax = fm.get("titular_maximo", 0.95)
    g = t["jug_gw"]
    vm = fm.get("vida_media_minutos") or fm["vida_media_jugador"]
    n = g["n_part"].clip(lower=1)
    tit = g.assign(s=(g["titular"] / n).clip(upper=1)).groupby(["team", "gw", "pos"])["s"].sum()
    tit = tit.unstack("pos", fill_value=0).stack().rename("s").reset_index()
    tit["w"] = pesos(tit["gw"], g["gw"].max(), vm)
    meta = tit.groupby(["team", "pos"]).apply(lambda d: (d["s"] * d["w"]).sum() / d["w"].sum(), include_groups=False)
    # La historia es de la plantilla actual (incluye partidos de fichajes en su club anterior): se lleva a
    # 1 portero y 10 de campo, respetando la formación habitual del equipo.
    meta = meta.unstack("pos").fillna(0)
    if "GKP" in meta.columns:
        meta["GKP"] = 1.0
    campo = [c for c in meta.columns if c != "GKP"]
    meta[campo] = meta[campo].mul(10.0 / meta[campo].sum(axis=1).replace(0, np.nan), axis=0)
    meta = meta.stack()
    out = {}
    for (team, pos), grupo in base.groupby(["team", "pos"]):
        objetivo = float(meta.get((team, pos), np.nan))
        ids = list(grupo.index)
        p0 = grupo["p_tit"].clip(0, 1).values
        for gw in gws:
            f = np.array([disp.at[i, gw] if i in disp.index else 1.0 for i in ids])
            p = p0.copy()
            libre = np.array([(i not in fijos) and fi > 0 for i, fi in zip(ids, f)])
            if not np.isnan(objetivo) and libre.any():
                for _ in range(6):
                    dif = objetivo - (f * p).sum()
                    if abs(dif) < 1e-3:
                        break
                    peso = f * p * (1 - p) * libre + 1e-6 * libre
                    if dif > 0:
                        peso = peso * (p < pmax)
                    if peso.sum() <= 0:
                        break
                    p = np.clip(p + dif * peso / (f * peso).sum().clip(min=1e-9) * (f > 0), 0, pmax if dif > 0 else 1)
                    p = np.where(libre, np.minimum(p, np.maximum(p0, pmax)), p0)
            for i, v in zip(ids, p):
                out[(i, gw)] = float(v)
    return out


def disponibilidad(j, eventos, gws):
    """Factor 0-1 de disponibilidad por jugador y jornada futura, a partir de status, chance y news."""
    dl = eventos.set_index("id")["deadline"]
    ahora = dl[gws[0]] if gws[0] in dl.index else pd.Timestamp.now(tz="UTC")
    filas = {}
    for _, r in j.iterrows():
        st = r["status"]
        ch = r["chance_of_playing_next_round"]
        f1 = 1.0 if st == "a" else (ch / 100.0 if not pd.isna(ch) else (0.5 if st == "d" else 0.0))
        vuelta = None
        mt = re.search(r"(?:back|until) (\d{1,2}) ([A-Z][a-z]{2})", str(r["news"] or ""))
        if mt and mt.group(2) in MESES:
            mes = MESES[mt.group(2)]
            anio = ahora.year + (1 if mes < ahora.month - 6 else 0)
            try:
                vuelta = pd.Timestamp(year=anio, month=mes, day=int(mt.group(1)), tz="UTC")
            except ValueError:
                vuelta = None
        fila = []
        for i, gw in enumerate(gws):
            if st == "a":
                f = 1.0
            elif st == "u":
                f = 0.0
            elif vuelta is not None:
                f = 1.0 if (gw in dl.index and dl[gw] >= vuelta) else (f1 if i == 0 else 0.0)
            elif st == "d":
                f = f1 if i == 0 else min(1.0, f1 + 0.5 * i)
            elif st == "s":
                f = f1 if i == 0 else 1.0
            else:  # lesionado sin fecha
                f = f1 if i == 0 else min(1.0, f1 + 0.2 * i)
            fila.append(f)
        filas[r["id"]] = fila
    return pd.DataFrame.from_dict(filas, orient="index", columns=gws)


# ---------------------------------------------------------------- tasas por 90

def tasas(t, cfg, dificultad=None):
    g = t["jug_gw"].copy()
    # Ajuste por rival: un xG logrado contra una defensa fuerte vale más que contra una débil.
    # Se divide la producción de cada partido por lo que ese rival suele permitir (y la localía),
    # y la proyección vuelve a multiplicarla por el rival futuro.
    if dificultad is not None:
        d = g.set_index(["team", "gw"]).index.map(lambda k: dificultad.get(k, 1.0))
        d = np.clip(np.asarray(d, dtype=float), 0.5, 2.0)
        g["xg"] = g["xg"] / d
        g["xa"] = g["xa"] / d
    # Un partido extraordinario (dos penales, un 4-0) no debe definir la tasa de todo el horizonte:
    # se recorta lo que un solo partido puede aportar de xG y de xA.
    # Penales (lista de Transfermarkt): el xG de los penales que pateó cada jugador sale de su producción
    # de juego; el xG de penales se proyecta aparte y se asigna al lanzador designado.
    cal_ = cfg.get("calibracion", {})
    if cal_.get("penales", False) and t.get("pen_intentos"):
        it = [t["pen_intentos"].get((int(e), int(w)), 0) for e, w in zip(g["element"], g["gw"])]
        g["xg"] = (g["xg"] - cal_.get("xg_penal", 0.79) * np.asarray(it, dtype=float)).clip(lower=0)
    tg, ta = cfg["forma"].get("tope_xg_partido"), cfg["forma"].get("tope_xa_partido")
    n = g["n_part"].clip(lower=1)
    if tg:
        g["xg"] = g["xg"].clip(upper=tg * n)
    if ta:
        g["xa"] = g["xa"].clip(upper=ta * n)
    # Si un solo partido concentra demasiado del xG+xA (ponderado) de un jugador, ese partido se acerca a su
    # promedio en los demás. En 2025-26, quienes tenían más del 40% de su xG+xA en un partido rindieron el 79%
    # de lo proyectado; el resto, el 101-104%. Solo se corrige a esos jugadores.
    beta = cfg["forma"].get("suavizar_mejor_partido", 0.0)
    umbral = cfg["forma"].get("concentracion_maxima", 0.4)
    if beta:
        ref = g["gw"].max()
        w = pesos(g["gw"], ref, cfg["forma"]["vida_media_jugador"])
        wxgi = w * (g["xg"] + g["xa"])
        tot = wxgi.groupby(g["element"]).transform("sum")
        mx = wxgi.groupby(g["element"]).transform("max")
        concentrado = (tot > 0.3) & (mx / tot.where(tot > 0) > umbral)
        jugados = (g["minutos"] > 0) & concentrado
        for col in ("xg", "xa"):
            sub = g.loc[jugados, ["element", col]]
            if not len(sub):
                continue
            idx_max = sub.groupby("element")[col].idxmax()
            suma = sub.groupby("element")[col].sum()
            cnt = sub.groupby("element")[col].count()
            top = sub.loc[idx_max.values].set_index("element")[col]
            otros = ((suma - top) / (cnt - 1).where(cnt > 1)).reindex(top.index)
            nuevo = np.where(otros.notna() & (top > otros), otros + (1 - beta) * (top - otros), top)
            g.loc[idx_max.values, col] = nuevo
    gw_ref = g["gw"].max()
    g["w"] = pesos(g["gw"], gw_ref, cfg["forma"]["vida_media_jugador"])
    f = cfg["forma"]

    # Prior por posición: tasa agregada de jugadores con 270+ minutos (sin pesos)
    tot = g.groupby("element").agg(min=("minutos", "sum"), pos=("pos", "first"))
    reg = tot[tot["min"] >= 270].index
    gp = g[g["element"].isin(reg)].groupby("pos")[["xg", "xa", "bonus", "atajadas", "minutos"]].sum()
    prior = gp[["xg", "xa", "bonus", "atajadas"]].div(gp["minutos"], axis=0) * 90

    # Prior de contribución defensiva: % de partidos 60+ en que cobró
    g60 = g[(g["minutos"] / g["n_part"].clip(lower=1)) >= 60]
    prior_dc = (g60.groupby("pos")["dc_hits"].sum() / g60.groupby("pos")["n_part"].sum()).fillna(0)

    # Descuentos: tarjetas, autogoles y penales fallados, en puntos por 90 (con el mismo ancla por posición)
    g["descuento"] = g["amarillas"] + 3 * g["rojas"] + 2 * g["autogoles"] + 2 * g["pen_fallados"] \
        if "amarillas" in g.columns else 0.0
    gd = g[g["element"].isin(reg)].groupby("pos")[["descuento", "minutos"]].sum()
    prior_desc = (gd["descuento"] / gd["minutos"] * 90).fillna(0)
    for c in ["xg", "xa", "bonus", "atajadas", "minutos", "descuento"]:
        g["w_" + c] = g["w"] * g[c]
    a = g.groupby("element").agg(
        pos=("pos", "first"), sx=("w_xg", "sum"), sa=("w_xa", "sum"), sb=("w_bonus", "sum"),
        ss=("w_atajadas", "sum"), sm=("w_minutos", "sum"), sd=("w_descuento", "sum"))
    pr = prior.reindex(a["pos"]).set_index(a.index)
    out = pd.DataFrame(index=a.index)
    out["xg90"] = encoger(a["sx"], a["sm"], pr["xg"].fillna(0), f["k_ataque"])
    out["xa90"] = encoger(a["sa"], a["sm"], pr["xa"].fillna(0), f["k_ataque"])
    out["bonus90"] = encoger(a["sb"], a["sm"], pr["bonus"].fillna(0), f["k_bonus"])
    out["atajadas90"] = encoger(a["ss"], a["sm"], pr["atajadas"].fillna(0), f["k_atajadas"])
    out["descuento90"] = encoger(a["sd"], a["sm"], prior_desc.reindex(a["pos"]).fillna(0).values, f.get("k_descuento", 900))

    g60 = g60.assign(w=pesos(g60["gw"], gw_ref, f["vida_media_jugador"]))
    d = g60.assign(wh=g60["w"] * g60["dc_hits"], wn=g60["w"] * g60["n_part"]).groupby("element")[["wh", "wn"]].sum()
    d = d.reindex(out.index).fillna(0)
    pdc = prior_dc.reindex(a["pos"]).fillna(0).values
    out["p_dc"] = (d["wh"] + 2 * pdc) / (d["wn"] + 2)
    return out


# ---------------------------------------------------------------- rivales

def fuerza_equipos(partidos, cfg):
    """Ataque y defensa relativos al promedio de la liga (1 = promedio; defensa >1 = concede más)."""
    p = partidos.copy()
    gw_ref = p["gw"].max()
    p["w"] = pesos(p["gw"], gw_ref, cfg["forma"]["vida_media_equipo"])
    mu = p["xgf"].mean()
    c = 3.0
    a = p.assign(wf=p["w"] * p["xgf"], wa=p["w"] * p["xga"]).groupby("team")[["wf", "wa", "w"]].sum()
    fuerza = pd.DataFrame({
        "ataque": (a["wf"] + c * mu) / (a["w"] + c) / mu,
        "defensa": (a["wa"] + c * mu) / (a["w"] + c) / mu,
    })
    loc = p[p["local"]]["xgf"].mean()
    vis = p[~p["local"]]["xgf"].mean()
    n = len(p) / 2
    r = (loc / vis * n + 1.15 * 40) / (n + 40)  # ventaja de local encogida hacia 1.15
    r = float(np.clip(r, 1.0, 1.4))
    return fuerza, mu, r


def factor_goles(t, cfg):
    """Goles reales / xG de la temporada (partidos jugados), encogido hacia 1 con `prior_partidos_goles`."""
    cal = cfg.get("calibracion", {})
    if not cal.get("calibrar_goles", False):
        return 1.0
    fx = t["fixtures"]
    jug = fx[fx["jugado"]]
    goles = float(jug["team_h_score"].fillna(0).sum() + jug["team_a_score"].fillna(0).sum())
    xg = float(t["jug_gw"]["xg"].sum())
    n = 2 * len(jug)
    k = float(cal.get("prior_partidos_goles", 100))
    if xg <= 0 or n == 0:
        return 1.0
    return float((goles + k * xg / n) / (xg + k * xg / n))


def partidos_futuros(t, gws):
    fx = t["fixtures"]
    fut = fx[fx["event"].isin(gws)]
    filas = []
    for _, r in fut.iterrows():
        filas.append({"gw": int(r["event"]), "team": r["team_h"], "rival": r["team_a"], "local": True})
        filas.append({"gw": int(r["event"]), "team": r["team_a"], "rival": r["team_h"], "local": False})
    return pd.DataFrame(filas)


# ---------------------------------------------------------------- puntos esperados

def proyectar(t, cfg, gws, ajuste_min=None):
    j = t["jugadores"]
    pts = cfg["puntuacion"]
    mins = modelo_minutos(t, cfg)
    from .datos import xg_equipos
    pas = xg_equipos(t)
    fuerza, mu, r = fuerza_equipos(pas, cfg)
    dificultad = None
    if cfg.get("calibracion", {}).get("ajuste_rival", False):
        hfp = np.where(pas["local"], np.sqrt(r), 1 / np.sqrt(r))
        pas = pas.assign(m=fuerza.reindex(pas["rival"])["defensa"].values * hfp)
        dificultad = pas.groupby(["team", "gw"])["m"].mean().to_dict()
    tas = tasas(t, cfg, dificultad)
    disp = disponibilidad(j, t["eventos"], gws)
    fut = partidos_futuros(t, gws)

    hf = {True: np.sqrt(r), False: 1 / np.sqrt(r)}
    fut["hf"] = fut["local"].map(hf)
    fut["hf_rival"] = (~fut["local"]).map(hf)
    fz = fuerza.reindex(fut["team"]).values
    fr = fuerza.reindex(fut["rival"]).values
    # Cruces desiguales: la diferencia real entre equipos supera a la que predicen las fuerzas por xG
    cal_f = cfg.get("calibracion", {})
    gam = float(cal_f.get("exponente_fuerza", 1.0))
    if gam != 1.0:
        fz = fz ** gam
        fr = fr ** gam
    fut["lam_favor"] = mu * fz[:, 0] * fr[:, 1] * fut["hf"]
    fut["lam_contra"] = mu * fr[:, 0] * fz[:, 1] * fut["hf_rival"]
    # Goles concedidos: el xG de la liga no es igual a sus goles. Para vallas invictas y goles en contra se usa
    # la razón goles/xG de la temporada (encogida hacia 1) y, opcionalmente, ceros extra sobre Poisson.
    fgc = factor_goles(t, cfg)
    fut["lam_contra"] = fut["lam_contra"] * fgc
    ceros = float(cal_f.get("ceros_extra", 0.0))
    fut["p_cs"] = ceros + (1 - ceros) * np.exp(-fut["lam_contra"])
    fut["mult_ataque"] = fr[:, 1] * fut["hf"]          # cuánto facilita el rival marcar
    fut["mult_atajadas"] = fr[:, 0] * fut["hf_rival"]  # cuánto ataca el rival

    base = j[["id", "team", "pos"]].set_index("id").join(mins).join(tas)
    base["p_tit"] = base["p_tit"].fillna(0.05)
    base["min_tit"] = base["min_tit"].fillna(75.0)
    base["p60_tit"] = base["p60_tit"].fillna(0.7)
    base["p_sup"] = base["p_sup"].fillna(0.15)
    base["min_sup"] = base["min_sup"].fillna(18.0)
    if "descuento90" not in base.columns:
        base["descuento90"] = 0.0
    for c in ["xg90", "xa90", "bonus90", "atajadas90", "p_dc", "descuento90"]:
        base[c] = base[c].fillna(base.groupby("pos")[c].transform("median")).fillna(0)
    # Un portero titular juega los 90: solo sale por lesión o expulsión.
    cal = cfg.get("calibracion", {})
    if cal.get("porteros_90", False):
        gk = base["pos"] == "GKP"
        base.loc[gk, "min_tit"] = 90.0
        base.loc[gk, "p60_tit"] = base.loc[gk, "p60_tit"].clip(lower=0.97)
    if ajuste_min:
        from .ajustes import aplicar_minutos
        base = aplicar_minutos(base, ajuste_min)
    # Las asistencias de FPL superan al xA (rebotes, penales provocados, desvíos): factor por posición.
    f_asist = cal.get("factor_asistencias", {})
    # Para el desglose: el mismo partido contra un rival promedio y en cancha neutral
    fut["mult_ataque_n"] = 1.0
    fut["lam_contra_n"] = mu * fz[:, 1] * fgc
    fut["p_cs_n"] = ceros + (1 - ceros) * np.exp(-fut["lam_contra_n"])

    # Penales esperados por equipo y partido, para el lanzador designado (y el segundo si el primero no juega)
    pen_on = bool(cal.get("penales", False) and t.get("pen_tasa"))
    pen_xg = {}
    if pen_on:
        orden = j.set_index("id")["penalties_order"]
        tasa_eq, tasa_liga = t["pen_tasa"]

        def m_esp(pid, gw):
            b = base.loc[pid]
            f = disp.at[pid, gw] if pid in disp.index else 1.0
            return f * (b["p_tit"] * b["min_tit"] + (1 - b["p_tit"]) * b["p_sup"] * b["min_sup"])
        for team, grupo in base.groupby("team"):
            o1 = [i for i in grupo.index if orden.get(i) == 1]
            o2 = [i for i in grupo.index if orden.get(i) == 2]
            tasa = tasa_eq.get(int(team), tasa_liga) * cal.get("xg_penal", 0.79)
            for gw in gws:
                s1 = min(1.0, m_esp(o1[0], gw) / 90) if o1 else 0.0
                if o1:
                    pen_xg[(o1[0], gw)] = tasa * s1
                if o2:
                    pen_xg[(o2[0], gw)] = tasa * (1 - s1) * min(1.0, m_esp(o2[0], gw) / 90)

    ptit = None
    if cfg["forma"].get("normalizar_titulares", False):
        ptit = titulares_normalizados(t, cfg, base, disp, gws, fijos=set((ajuste_min or {}).keys()))

    filas = []
    for pid, b in base.iterrows():
        eq = fut[fut["team"] == b["team"]]
        for _, p in eq.iterrows():
            f = disp.at[pid, p["gw"]] if pid in disp.index else 1.0
            pt = ptit.get((pid, p["gw"]), b["p_tit"]) if ptit is not None else b["p_tit"]
            p_juega = f * (pt + (1 - pt) * b["p_sup"])
            p60 = f * pt * b["p60_tit"]
            m = f * (pt * b["min_tit"] + (1 - pt) * b["p_sup"] * b["min_sup"])
            pos = b["pos"]
            xpen = pen_xg.get((pid, p["gw"]), 0.0) if pen_on else 0.0  # por partido, no depende del rival
            xg = b["xg90"] * m / 90 * p["mult_ataque"] + xpen
            xa = b["xa90"] * m / 90 * p["mult_ataque"] * f_asist.get(b["pos"], 1.0)
            c = {
                "aparicion": p_juega + p60,
                "goles": xg * pts["gol"][pos],
                "asist": xa * pts["asistencia"],
                "cs": p60 * p["p_cs"] * pts["porteria_cero"][pos],
                "dc": (p60 * b["p_dc"] * pts["contribucion_defensiva"]) if pos != "GKP" else 0.0,
                "bonus": b["bonus90"] * m / 90,
                "conc": 0.0, "atajadas": 0.0,
                "descuentos": -b["descuento90"] * m / 90 if cal.get("descontar_tarjetas", False) else 0.0,
            }
            if pos in ("GKP", "DEF"):
                c["conc"] = -p60 * float(esperanza_piso(p["lam_contra"], pts["goles_en_contra_por_punto"]))
            if pos == "GKP":
                lam_s = b["atajadas90"] * p["mult_atajadas"]
                c["atajadas"] = p60 * float(esperanza_piso(lam_s, pts["atajadas_por_punto"]))
            # Versión neutral (rival promedio, sin localía): separa el efecto del calendario
            n = {
                "aparicion": c["aparicion"],
                "ataque": xpen * pts["gol"][pos] + (b["xg90"] * pts["gol"][pos]
                           + b["xa90"] * f_asist.get(pos, 1.0) * pts["asistencia"]) * m / 90,
                "defensa": p60 * p["p_cs_n"] * pts["porteria_cero"][pos] + c["dc"],
                "bonus": c["bonus"] + c["descuentos"],
            }
            if pos in ("GKP", "DEF"):
                n["defensa"] -= p60 * float(esperanza_piso(p["lam_contra_n"], pts["goles_en_contra_por_punto"]))
            if pos == "GKP":
                n["defensa"] += p60 * float(esperanza_piso(b["atajadas90"], pts["atajadas_por_punto"]))
            total = sum(c.values())
            filas.append({"id": pid, "gw": p["gw"], "rival": p["rival"], "local": p["local"],
                          "xmin": m, "p60": p60, "p_juega": p_juega, "xg": xg, "xa": xa, "p_cs": p["p_cs"],
                          **c, "xpts": total,
                          "n_aparicion": n["aparicion"], "n_ataque": n["ataque"], "n_defensa": n["defensa"],
                          "n_bonus": n["bonus"], "calendario": total - sum(n.values())})
    det = pd.DataFrame(filas)
    matriz = det.pivot_table(index="id", columns="gw", values="xpts", aggfunc="sum").reindex(
        columns=gws).fillna(0.0)
    matriz = matriz.reindex(j["id"]).fillna(0.0)
    # Probabilidad de jugar en cada jornada (con doble jornada, la de jugar al menos uno; aproximada por la suma)
    pjuega = det.pivot_table(index="id", columns="gw", values="p_juega", aggfunc="sum").reindex(
        columns=gws).fillna(0.0).clip(upper=1.0).reindex(j["id"]).fillna(0.0)
    return {"matriz": matriz, "pjuega": pjuega, "detalle": det, "base": base, "fuerza": fuerza, "mu": mu,
            "ventaja_local": r, "futuros": fut, "disponibilidad": disp}
