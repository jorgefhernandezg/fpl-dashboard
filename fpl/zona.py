"""Propiedad efectiva de los equipos de tu zona del ranking.

El porcentaje de propiedad que publica FPL es el de todos los equipos, incluidos millones de abandonados o
débiles. Tus rivales directos (los que están cerca de tu puesto) tienen mucho más a los jugadores populares.
Aquí se mide: se toma una muestra de equipos de la clasificación general cerca de tu puesto, se bajan sus
alineaciones de la última jornada cerrada y se calcula la propiedad efectiva (EO) de cada jugador:
el promedio del multiplicador (0 en el banco, 1 titular, 2 capitán, 3 triple capitán).

Para la jornada siguiente se ajusta por las transferencias desde entonces (cambio de la propiedad global)
y se mezcla con la propiedad global según el tamaño de la muestra. La muestra se guarda por jornada en
data/zona/ y se baja una sola vez por jornada.
"""
import json
import os
import random

import numpy as np
import pandas as pd

LIGA_GENERAL = 314
POR_PAGINA = 50


def _muestrear(fuente, rank, gw, team_id, c):
    ancho = float(c.get("ancho", 0.25))
    paginas = int(c.get("paginas", 15))
    por_pagina = int(c.get("por_pagina", 10))
    lo = max(1, int(rank * (1 - ancho)))
    hi = max(lo + POR_PAGINA, int(rank * (1 + ancho)))
    rng = random.Random(1000 * gw + 7)
    pags = sorted(rng.sample(range(lo // POR_PAGINA + 1, hi // POR_PAGINA + 1),
                             min(paginas, max(1, (hi - lo) // POR_PAGINA))))
    entradas = []
    for p in pags:
        try:
            st = fuente.get("leagues-classic/%d/standings/?page_standings=%d" % (LIGA_GENERAL, p))
        except Exception:
            continue
        res = [r for r in st.get("standings", {}).get("results", []) if r.get("entry") != team_id]
        entradas += [(r["entry"], r.get("rank")) for r in rng.sample(res, min(por_pagina, len(res)))]
    equipos = []
    for e, rk in entradas:
        try:
            pk = fuente.get("entry/%d/event/%d/picks/" % (e, gw))
        except Exception:
            continue
        if pk.get("active_chip") == "freehit":
            continue  # su equipo de esa jornada no es el que tendrá después
        equipos.append({"entry": e, "rank": rk, "chip": pk.get("active_chip"),
                        "picks": [[x["element"], x["multiplier"], x["position"]] for x in pk["picks"]]})
    return {"gw": gw, "rank_usuario": rank, "rango": [lo, hi], "paginas": pags, "equipos": equipos}


def medir(fuente, rank, gw, team_id, cfg, carpeta):
    """Muestra de la zona para la jornada gw (cerrada). Se reutiliza si ya está guardada."""
    c = cfg.get("zona", {})
    os.makedirs(carpeta, exist_ok=True)
    ruta = os.path.join(carpeta, "gw%d.json" % gw)
    if os.path.exists(ruta):
        with open(ruta) as f:
            m = json.load(f)
        # Si tu puesto cambió mucho desde que se tomó la muestra, se vuelve a medir
        if abs(np.log(max(rank, 1) / max(m.get("rank_usuario", rank), 1))) < 0.4:
            return m
    m = _muestrear(fuente, rank, gw, team_id, c)
    if len(m["equipos"]) >= 20:
        with open(ruta, "w") as f:
            json.dump(m, f)
    return m


def resumen(m, index):
    """Propiedad, titularidad y EO por jugador en la muestra (fracciones de equipos).

    Los chips de esa jornada no se repiten la siguiente: el triple capitán cuenta como capitán normal y,
    con Bench Boost, el banco cuenta como banco (si la muestra no guarda la posición, ese equipo no cuenta
    para la EO, solo para la propiedad)."""
    eq = m["equipos"]
    prop = pd.Series(0.0, index=index)
    tit = pd.Series(0.0, index=index)
    eo = pd.Series(0.0, index=index)
    n_eo = 0
    for e in eq:
        bb = e.get("chip") == "bboost"
        con_pos = all(len(x) > 2 for x in e["picks"])
        cuenta_eo = not (bb and not con_pos)
        n_eo += cuenta_eo
        for x in e["picks"]:
            el, mu = x[0], min(x[1], 2)
            if bb and con_pos and x[2] > 11:
                mu = 0
            if el in prop.index:
                prop[el] += 1
                if cuenta_eo:
                    tit[el] += mu > 0
                    eo[el] += mu
    n = len(eq)
    return prop / max(n, 1), tit / max(n_eo, 1), eo / max(n_eo, 1), n
    return prop / max(n, 1), tit / max(n, 1), eo / max(n, 1), n


def eo_zona(m, jug, prop_global_gw, cfg):
    """EO esperada en tu zona para la próxima jornada.

    jug: jugadores con 'id' y 'propiedad' (global, %, hoy). prop_global_gw: propiedad global (%) de cada
    jugador en la jornada de la muestra, para ajustar por las transferencias desde entonces."""
    c = cfg.get("zona", {})
    j = jug.set_index("id")
    prop, tit, eo, n = resumen(m, j.index)
    hoy = j["propiedad"].fillna(0) / 100
    antes = (prop_global_gw.reindex(j.index) / 100).fillna(hoy)
    razon = ((hoy + 0.005) / (antes + 0.005)).clip(0.5, 2.0)
    eo_aj = eo * razon
    # Mezcla con la global según el tamaño de la muestra (con n0 equipos "a priori")
    n0 = float(c.get("prior", 30))
    w = n / (n + n0)
    # La global se lleva a la escala de EO de la zona: titular ≈ 90 % de los dueños, más la capitanía
    glob = hoy * 0.9
    out = w * eo_aj + (1 - w) * glob
    info = {"gw_muestra": int(m["gw"]), "equipos": int(n), "rango": m["rango"], "peso_muestra": round(w, 2)}
    return out, prop, info


def chips_usados(fuente, m, ruta=None, limite=19):
    """Agrega a cada equipo de la muestra los chips que ya usó (de su historial) y resume qué fracción
    todavía tiene cada chip de la primera mitad (hasta la jornada `limite`)."""
    cambiado = False
    for e in m["equipos"]:
        if "chips_hist" in e:
            continue
        try:
            h = fuente.get("entry/%d/history/" % e["entry"])
            e["chips_hist"] = [[c["name"], int(c["event"])] for c in h.get("chips", [])]
            cambiado = True
        except Exception:
            pass
    if cambiado and ruta:
        with open(ruta, "w") as f:
            json.dump(m, f)
    con = [e for e in m["equipos"] if "chips_hist" in e]
    disp = {}
    for chip in ("freehit", "bboost", "3xc", "wildcard"):
        disp[chip] = round(sum(not any(n == chip and ev <= limite for n, ev in e["chips_hist"]) for e in con)
                           / max(len(con), 1), 3)
    return {"equipos": len(con), "disponible_primera_mitad": disp}
