"""Corrida completa: descarga, proyecta, evalúa transferencias y escribe los resultados.

Uso:
    python -m fpl.main                 # contra la API real
    python -m fpl.main --local carpeta # contra respuestas guardadas (pruebas)
"""
import argparse
import json
import os
import time
import tomllib

import numpy as np
import pandas as pd

from . import zona, ajustes, chips, datos, diagnosticos, modelo, momento, predicciones, transferencias
from .api import Fuente

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TAM_BLOQUE = 200


def ni(x):
    return 0 if x is None or pd.isna(x) else int(x)


def r2(x, d=2):
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return None
    return round(float(x), d)


def cruces_destacados(fut, equipos, gws, n=4):
    """Por jornada, los partidos más desiguales: goles esperados a favor menos en contra."""
    ab = equipos.set_index("team")["abrev"]
    f = fut.assign(dif=fut["lam_favor"] - fut["lam_contra"])
    out = {}
    for g in gws:
        d = f[f["gw"] == g].sort_values("dif", ascending=False).head(n)
        out[int(g)] = [{"e": ab.get(r["team"], ""), "rival": ab.get(r["rival"], ""), "local": bool(r["local"]),
                        "gf": round(float(r["lam_favor"]), 2), "gc": round(float(r["lam_contra"]), 2),
                        "cs": round(float(r["p_cs"]), 2)} for _, r in d.iterrows()]
    return out


def ejecutar(local=None, salida=None, ahora=None):
    t0 = time.time()
    with open(os.path.join(RAIZ, "config.toml"), "rb") as f:
        cfg = tomllib.load(f)
    salida = salida or os.path.join(RAIZ, "data")
    fuente = Fuente(local=local)

    raw = datos.descargar(fuente)
    t = datos.tablas(raw)
    ev = t["eventos"]
    ahora = ahora or pd.Timestamp.now(tz="UTC")
    gw_actual = int(ev.loc[ev["is_current"] == True, "id"].iloc[0]) if ev["is_current"].any() else 0
    gw_sig = int(ev.loc[ev["is_next"] == True, "id"].iloc[0]) if ev["is_next"].any() else gw_actual + 1
    H = cfg["horizonte"]["jornadas"]
    gws = [g for g in range(gw_sig, gw_sig + H) if g <= 38]
    H = len(gws)
    deadline = ev.set_index("id")["deadline"][gw_sig]

    aj = ajustes.cargar(cfg, t["jugadores"])
    from . import penales
    info_pen = penales.cargar(t, cfg, gw_actual)
    proy = modelo.proyectar(t, cfg, gws, aj["minutos"])
    X = proy["matriz"]
    pesos_gw = np.power(cfg["horizonte"]["descuento"], np.arange(H))
    diag = diagnosticos.diagnosticos(t, cfg)

    # --- tu equipo ---
    team_id = int(os.environ.get("FPL_TEAM_ID") or cfg["equipo"]["team_id"])
    cfg["equipo"]["team_id"] = team_id
    est = transferencias.estado_equipo(fuente, team_id, t, gw_actual, gw_sig)
    aplicar_cambios_hechos(est, cfg, t["jugadores"], gw_sig, aj["avisos"])
    ft_cfg = cfg["equipo"]["transferencias_libres"]
    ft = int(ft_cfg) if ft_cfg else est["ft_estimadas"]
    eo, info_zona, prop_zona = eo_rivales(fuente, t, est, gw_actual, cfg, team_id, salida)
    est["zona"] = {"info": info_zona, "prop": prop_zona, "eo_global": propiedad_efectiva(t, gw_actual, cfg)}
    evalu = transferencias.Evaluador(X, t["jugadores"], cfg, eo, pjuega=proy["pjuega"])
    busq = transferencias.buscar(evalu, est["plantilla"], est["banco"], est["venta"], cfg, aj=aj)
    planes, plan_libre = transferencias.planificar(X, t["jugadores"], cfg, eo, est, ft, busq, aj, pjuega=proy["pjuega"])
    if (aj["comprar"] or aj["vender"]) and planes and not planes[0]["cumple"]:
        aj["avisos"].append("Ningún plan de 2 semanas cumple tus listas de comprar/vender con las transferencias "
                            "libres y el dinero disponibles; se muestra el mejor plan sin esa condición.")
    gan_plan = sum(p["mov"]["hT"] for p in planes[0]["pasos"] if p["mov"])
    vig = chips.vigentes(raw["boot"], est["chips"], gw_sig)
    hasta = max([v["hasta"] for v in vig], default=gw_sig)
    cal_chips = chips.calendario_hasta(t["fixtures"], t["equipos"], gw_sig, hasta)
    # Titulares habituales que probablemente no jueguen la próxima jornada (lesión, sanción o sin partido)
    det1 = proy["detalle"][proy["detalle"]["gw"] == gw_sig].groupby("id")["xmin"].sum()
    jj = t["jugadores"].set_index("id")
    bajas = [{"id": int(i), "n": jj.at[i, "web_name"]} for i in est["plantilla"]
             if proy["base"].at[i, "p_tit"] >= 0.6 and det1.get(i, 0.0) < 20]
    dl = ev.set_index("id")["deadline"]
    semanas = {int(g): max((dl[g] - ahora).total_seconds() / (7 * 86400), 0.0) for g in gws if g in dl.index}
    rchips = chips.evaluar(X, t["jugadores"], est, gws, gw_sig, raw["boot"], cfg, gan_plan,
                           extra={"calendario": cal_chips, "bajas": bajas, "eo": eo, "semanas": semanas, "ft": ft,
                                  "cal": proy["detalle"].pivot_table(index="id", columns="gw", values="calendario",
                                                                      aggfunc="sum").reindex(index=X.index,
                                                                                             columns=X.columns).fillna(0.0),
                                  "cruces": cruces_destacados(proy["futuros"], t["equipos"], gws)})

    # --- registro de predicciones y validación ---
    ruta_reg = os.path.join(salida, "predicciones.csv")
    reg, escrito = predicciones.actualizar_registro(ruta_reg, gw_sig, deadline, ahora, X,
                                                    proy["detalle"], t["jugadores"])
    valid = predicciones.validar(reg, t)
    _fx = t["fixtures"]
    _abiertos = _fx[(_fx["event"] == gw_actual) & (_fx["finished"] != True)]
    print(f"GW{gw_actual} cerrada: {gw_actual in predicciones.jornadas_cerradas(t)} | partidos sin confirmar: "
          + ", ".join(f"{r.team_h}-{r.team_a} (prov={r.get('finished_provisional')}, inicio={r.get('kickoff_time')})"
                      for _, r in _abiertos.iterrows()))
    auditoria = auditar_capitania(fuente, team_id, reg, t)

    # --- salida ---
    res = armar_salida(t, cfg, proy, diag, est, busq, planes, ft, gws, gw_actual, gw_sig, deadline,
                       ahora, valid, auditoria, pesos_gw, eo, rchips, raw["boot"], aj, plan_libre, info_pen)
    res["meta"]["segundos"] = round(time.time() - t0, 1)
    res["meta"]["llamadas_api"] = fuente.llamadas
    escribir(res, salida)
    return res


def aplicar_cambios_hechos(est, cfg, jugadores, gw_sig, avisos):
    """Transferencias que ya hiciste para la próxima jornada, anotadas en config.toml.

    La API pública de FPL no muestra las transferencias de una jornada hasta su deadline; sin esto el modelo
    seguiría viendo tu plantilla y tus libres de antes. Solo se aplican si la jornada anotada es la próxima
    y si el cambio todavía no aparece en los datos de FPL."""
    ch = cfg["equipo"].get("cambios_hechos") or {}
    if not ch or int(ch.get("gw", -1)) != gw_sig:
        return
    j = jugadores.set_index("id")
    for c in ch.get("cambios", []) or []:
        if len(c) < 2:
            avisos.append("Cambio mal escrito en cambios_hechos: %s" % (c,))
            continue
        sale, entra = ajustes.resolver(c[0], jugadores, avisos), ajustes.resolver(c[1], jugadores, avisos)
        if sale is None or entra is None:
            continue
        if entra in est["plantilla"] or sale not in est["plantilla"]:
            continue  # ya aplicado (FPL ya lo muestra) o no corresponde a tu plantilla
        precio = int(round(float(c[2]) * 10)) if len(c) > 2 else int(j.at[entra, "now_cost"])
        venta_real = int(round(float(c[3]) * 10)) if len(c) > 3 else None
        est["plantilla"][est["plantilla"].index(sale)] = entra
        venta_modelo = est["venta"].pop(sale, int(j.at[sale, "now_cost"]))
        est["banco"] += (venta_real if venta_real is not None else venta_modelo) - precio
        est["venta"][entra] = precio
        est["compra"][entra] = precio
        est["pendientes"].append({"element_out": int(sale), "element_in": int(entra), "manual": True})
        est["ft_estimadas"] = max(0, est["ft_estimadas"] - 1)


def eo_rivales(fuente, t, est, gw_actual, cfg, team_id, salida):
    """EO de tus rivales directos: medida en una muestra de equipos de tu zona del ranking
    (cfg decision.eo_fuente = "zona"), o la global aproximada si no se puede medir."""
    global_ = propiedad_efectiva(t, gw_actual, cfg)
    if cfg["decision"].get("eo_fuente", "global") != "zona":
        return global_, None, None
    rank = (est.get("entrada") or {}).get("summary_overall_rank")
    cerradas = predicciones.jornadas_cerradas(t)
    gw_m = max([g for g in cerradas if g <= gw_actual], default=None)
    if not rank or gw_m is None:
        return global_, None, None
    try:
        m = zona.medir(fuente, int(rank), int(gw_m), team_id, cfg, os.path.join(salida, "zona"))
        ruta_reg = os.path.join(salida, "predicciones.csv")
        reg = pd.read_csv(ruta_reg) if os.path.exists(ruta_reg) else pd.DataFrame(columns=["gw", "element", "propiedad"])
        pg = reg[reg["gw"] == gw_m].drop_duplicates("element").set_index("element")["propiedad"]
        eo, prop, info = zona.eo_zona(m, t["jugadores"], pg, cfg)
        if info["equipos"] < 20:
            raise ValueError("muestra muy chica (%d equipos)" % info["equipos"])
        print("EO de tu zona: %d equipos de los puestos %s (GW%d)" % (info["equipos"], info["rango"], gw_m))
        try:
            info["chips"] = zona.chips_usados(fuente, m, os.path.join(salida, "zona", "gw%d.json" % gw_m))
            print("Chips sin usar en tu zona (primera mitad):", info["chips"])
        except Exception as e:
            print("No se pudieron leer los chips de la zona:", e)
        return eo, info, prop
    except Exception as e:  # sin muestra: se usa la global
        print("EO de tu zona no disponible (%s); se usa la global" % e)
        return global_, None, None


def propiedad_efectiva(t, gw_actual, cfg):
    """Propiedad efectiva aproximada (0-1+): propiedad, y para el capitán más elegido del campo se suma
    la parte de sus dueños que lo capitanea. La API pública no da la capitanía del resto."""
    j = t["jugadores"].set_index("id")
    eo = (j["propiedad"].fillna(0) / 100.0).copy()
    ev = t["eventos"].set_index("id")
    cap = ev["most_captained"].get(gw_actual) if "most_captained" in ev.columns else None
    if cap is not None and not pd.isna(cap) and int(cap) in eo.index:
        eo[int(cap)] *= 1 + cfg["decision"].get("capitania_campo", 0.6)
    return eo


def auditar_capitania(fuente, team_id, reg, t):
    if len(reg) == 0:
        return []
    cerradas = predicciones.jornadas_cerradas(t)
    reales = t["jug_gw"].groupby(["gw", "element"])["puntos"].sum()
    filas = []
    for gw in sorted(set(reg["gw"]) & cerradas):
        try:
            p = fuente.get("entry/%d/event/%d/picks/" % (team_id, gw))
        except Exception:
            continue
        ids = [x["element"] for x in p["picks"]]
        cap = next((x["element"] for x in p["picks"] if x["is_captain"]), None)
        pr = reg[(reg["gw"] == gw) & reg["element"].isin(ids)].set_index("element")["xpts"]
        if cap is None or len(pr) == 0:
            continue
        sugerido = int(pr.idxmax())
        ev = t["eventos"].set_index("id")
        campo = ev["most_captained"].get(gw) if "most_captained" in ev.columns else None
        campo = int(campo) if campo is not None and not pd.isna(campo) else None
        filas.append({"gw": int(gw), "capitan": int(cap), "xp_capitan": r2(pr.get(cap, 0)),
                      "real_capitan": int(reales.get((gw, cap), 0)),
                      "sugerido": sugerido, "xp_sugerido": r2(pr.max()),
                      "real_sugerido": int(reales.get((gw, sugerido), 0)),
                      "campo": campo, "real_campo": int(reales.get((gw, campo), 0)) if campo else None,
                      "chip": p.get("active_chip"),
                      "picks": [[int(x["element"]), int(x["multiplier"]), int(x["position"]),
                                 int(reales.get((gw, x["element"]), 0))] for x in p["picks"]],
                      "autosubs": [[int(a["element_in"]), int(a["element_out"])] for a in p.get("automatic_subs", [])]})
    return filas


def armar_salida(t, cfg, proy, diag, est, busq, planes, ft, gws, gw_actual, gw_sig, deadline, ahora,
                 valid, auditoria, pesos_gw, eo, rchips, boot, aj, plan_libre, info_pen=None):
    j = t["jugadores"].set_index("id")
    X = proy["matriz"]
    b = proy["base"]
    det = proy["detalle"]
    H = len(gws)
    xpt = (X * pesos_gw).sum(axis=1)
    sig = det[det["gw"] == gw_sig].groupby("id").agg(xmin=("xmin", "sum"), p60=("p60", "max"),
                                                     p_cs=("p_cs", "mean"))
    plantilla = est["plantilla"]
    gws_pas, u_pts, u_min, u_tot, u_det = diagnosticos.ultimas(t, 5)
    w = pd.Series(pesos_gw, index=gws)
    dd = det.assign(w=det["gw"].map(w))
    comp = {}
    for k_, col in (("min", "n_aparicion"), ("ata", "n_ataque"), ("def", "n_defensa"),
                    ("bon", "n_bonus"), ("cal", "calendario")):
        comp[k_] = (dd[col] * dd["w"]).groupby(dd["id"]).sum()
    involucrados = set(plantilla)
    for pl in planes[:6]:
        for paso in pl["pasos"]:
            if paso["mov"]:
                involucrados |= set(np.atleast_1d(paso["mov"]["entra"])) | set(np.atleast_1d(paso["mov"]["sale"]))
    if rchips.get("detalle"):
        for dch in rchips["detalle"]:
            if dch.get("wildcard"):
                involucrados |= set(dch["wildcard"]["entran"])
    for m in busq["simples"][:40]:
        involucrados |= {m["entra"], m["sale"]}
    for m in busq["dobles"][:20]:
        involucrados |= set(m["entra"]) | set(m["sale"])

    jugadores = []
    for pid, r in j.iterrows():
        if r["status"] == "u" and pid not in involucrados:
            continue
        d = diag.loc[pid] if pid in diag.index else None
        if pid not in involucrados and (d is None or d["minutos"] == 0) and xpt.get(pid, 0) < 0.5:
            continue
        rec = {
            "id": int(pid), "n": r["web_name"], "e": r["abrev"], "t": int(r["team"]), "p": r["pos"],
            "$": r2(r["precio"], 1), "own": r2(r["propiedad"], 1), "st": r["status"],
            "news": r["news"] if isinstance(r["news"], str) else "", "pen": int(r["penalties_order"]) if r["penalties_order"] == 1 else 0,
            "ep": r2(r["ep_next"], 1),
            "neto": ni(r["transfers_in_event"]) - ni(r["transfers_out_event"]),
            "xp": [r2(v) for v in X.loc[pid].values], "xpt": r2(xpt[pid]),
            "pjg": [r2(v) for v in proy["pjuega"].loc[pid].values],
            "xmin": r2(sig["xmin"].get(pid, 0), 0), "p60": r2(sig["p60"].get(pid, 0)),
            "ptit": r2(b.at[pid, "p_tit"]), "xg90": r2(b.at[pid, "xg90"]), "xa90": r2(b.at[pid, "xa90"]),
            "pdc": r2(b.at[pid, "p_dc"]) if r["pos"] != "GKP" else None,
            "eo": r2(eo.get(pid, 0), 3),
            "eog": r2(est["zona"]["eo_global"].get(pid, 0), 3),
            "ownz": (r2(100 * est["zona"]["prop"].get(pid, 0), 1) if est["zona"]["prop"] is not None else None),
            "proy": r2(r["proy_precio"], 0),
            "c": [r2(comp[k_].get(pid, 0.0)) for k_ in ("min", "ata", "def", "bon", "cal")],
        }
        if pid in aj["minutos"]:
            rec["aj_min"] = aj["minutos"][pid]
        if pid in u_tot.index:
            ut = u_tot.loc[pid]
            rec.update({
                "ult": [None if pd.isna(v) else int(v) for v in u_pts.loc[pid].values],
                "ultd": {c: [None if pd.isna(v) else round(float(v), 2) for v in u_det[c].loc[pid].values]
                         for c in u_det if pid in u_det[c].index},
                "ultmin": [None if pd.isna(v) else int(v) for v in u_min.loc[pid].values],
                "ult_tit": ni(ut["tit"]), "ult_part": ni(ut["partidos"]), "ult_min": ni(ut["min"]),
                "ult_ga": ni(ut["goles"]) + ni(ut["asist"]), "ult_dc": ni(ut["dc"]),
                "ult_xgi90": r2(ut["xgi"] * 90 / ut["min"]) if ut["min"] > 0 else None,
            })
        if d is not None:
            rec.update({
                "pj": ni(d["pj"]), "min": ni(d["minutos"]),
                "pts": ni(d["pts"]), "med": r2(d["pts_mediana"], 1), "media": r2(d["pts_media"], 1),
                "conc": r2(d["concentracion"]), "sinmejor": r2(d["pts_sin_mejor"], 1),
                "g": ni(d["goles"]), "xg": r2(d["xg"]), "bz": r2(d["brecha_z"]),
                "reg": r2(d["regularidad"]), "xgi_rec": r2(d["xgi90_rec"]), "xgi_temp": r2(d["xgi90_temp"]),
                "tend": r2(d["tendencia"]),
                "gwm": ni(d["gw_mejor"]) if not pd.isna(d["gw_mejor"]) else None,
                "hace": ni(d["hace"]) if not pd.isna(d["hace"]) else None,
                "cxgi": r2(d["conc_xgi"]), "cpct": r2(d["conc_pct"]),
                "f": [k for k, c in (("haul", "alerta_haul"), ("suerte", "alerta_suerte"),
                                     ("forma", "en_forma")) if bool(d[c])],
            })
        jugadores.append(rec)

    # --- alineación recomendada para la siguiente GW ---
    pos = [j.at[i, "pos"] for i in plantilla]
    xi, cap, _ = transferencias.mejor_xi(X.loc[plantilla, gw_sig].values, pos)
    xs = X.loc[plantilla, gw_sig].values
    # Capitán con protección de rank: un jugador muy capitaneado por el campo solo se deja de lado si otro lo
    # supera por un margen claro (en GW12, Groß 4.7 vs Haaland 4.4 no alcanzaba: Haaland hizo 9 y Groß 2).
    cap, vice, _ = transferencias.elegir_capitan(xs, xi, plantilla, pos, eo,
                                                 cfg["decision"].get("aversion_capitania", 0.0))
    banco = sorted([i for i in range(15) if i not in xi], key=lambda i: (pos[i] != "GKP", -xs[i]))

    def mov(m):
        return {k: (v if not isinstance(v, (np.integer, np.floating)) else v.item()) for k, v in m.items()}

    por_salida = {}
    for m in busq["simples"]:
        lst = por_salida.setdefault(int(m["sale"]), [])
        if len(lst) < 3:
            lst.append(mov(m))

    entrada = est["entrada"]
    eqs = t["equipos"].set_index("team")
    fz = proy["fuerza"]
    fut = proy["futuros"]
    from .datos import xg_equipos
    pas = xg_equipos(t)
    pas = pas[pas["gw"].isin(gws_pas)]
    calendario = []
    for team, e in eqs.iterrows():
        f = fut[fut["team"] == team]
        fp = pas[pas["team"] == team].sort_values("gw")
        calendario.append({
            "t": int(team), "e": e["abrev"], "nombre": e["equipo"],
            "ataque": r2(fz.at[team, "ataque"]) if team in fz.index else None,
            "defensa": r2(fz.at[team, "defensa"]) if team in fz.index else None,
            "pasados": [[int(r["gw"]), eqs.at[r["rival"], "abrev"], bool(r["local"]), r2(r["xgf"]), r2(r["xga"])]
                        for _, r in fp.iterrows()],
            "partidos": [[int(r["gw"]), eqs.at[r["rival"], "abrev"], bool(r["local"]),
                          r2(r["lam_favor"]), r2(r["p_cs"])] for _, r in f.iterrows()],
        })

    hist = [{"gw": h["event"], "puntos": h["points"], "rank": h["overall_rank"],
             "promedio": int(t["eventos"].set_index("id")["average_entry_score"].get(h["event"], 0) or 0),
             "transf": h["event_transfers"], "golpe": h["event_transfers_cost"],
             "banco_pts": h["points_on_bench"]} for h in est["historial"]]

    meta = {
        "generado": ahora.isoformat(), "gw_actual": gw_actual, "gw_siguiente": gw_sig,
        "deadline": deadline.isoformat(), "gws": gws, "horizonte": H, "pesos": [r2(p, 3) for p in pesos_gw],
        "equipo": {"id": cfg["equipo"]["team_id"], "nombre": entrada.get("name"),
                   "manager": (str(entrada.get("player_first_name", "")) + " "
                               + str(entrada.get("player_last_name", ""))).strip(),
                   "puntos": entrada.get("summary_overall_points"), "rank": entrada.get("summary_overall_rank"),
                   "banco": est["banco"] / 10, "ft": ft, "ft_estimadas": est["ft_estimadas"],
                   "ft_configuradas": bool(cfg["equipo"]["transferencias_libres"]),
                   "pendientes": [{"entra": int(p["element_in"]), "sale": int(p["element_out"])}
                                  for p in est["pendientes"]]},
        "zona": est["zona"]["info"],
        "modelo": {"mu": r2(proy["mu"], 3), "ventaja_local": r2(proy["ventaja_local"], 3),
                   "vida_media": cfg["forma"]["vida_media_jugador"], "k_ataque": cfg["forma"]["k_ataque"],
                   "umbral_ft": cfg["decision"]["umbral_transferencia_libre"],
                   "margen_golpe": cfg["decision"]["margen_golpe"],
                   "aversion_riesgo": cfg["decision"].get("aversion_riesgo", 0.0),
                   "valor_dinero": cfg["decision"].get("valor_dinero", 0.0),
                   "modo_dinero": cfg["decision"].get("modo_dinero", "opcion"),
                   "factor_opcion_dinero": cfg["decision"].get("factor_opcion_dinero", 0.5),
                   "permitir_golpes": bool(cfg["decision"].get("permitir_golpes", False))},
        "gws_pasados": gws_pas,
        "chips_umbral_wc": cfg.get("chips", {}).get("wildcard", 10.0),
        "penales": info_pen,
        "ajustes": {"minutos": {str(k): v for k, v in aj["minutos"].items()},
                    "no_vender": aj["no_vender"], "no_comprar": aj["no_comprar"],
                    "vender": aj["vender"], "comprar": aj["comprar"], "avisos": aj["avisos"],
                    "plan_sin_restricciones": r2(plan_libre["total"]) if plan_libre else None},
        "chips": [{"gw": int(c["event"]), "chip": c["name"]} for c in est["chips"]],
        "historial": hist,
    }
    def paso_json(p):
        return {"n": p["n"], "valor": r2(p["valor"]), "ft": p.get("ft"), "mov": mov(p["mov"]) if p["mov"] else None}

    def plan_json(pl):
        return {"total": r2(pl["total"]), "ft_final": pl["ft_final"], "golpes": pl["golpes"], "cumple": pl["cumple"],
                "pasos": [paso_json(p) for p in pl["pasos"]]}

    # Escenario "si se recupera": para quien sale estando en duda, el mismo cambio con ese jugador apto
    lam = cfg["decision"].get("aversion_riesgo", 0.0)
    umbral = cfg["decision"]["umbral_transferencia_libre"]
    pj = proy["pjuega"]
    cache = {}

    def evaluador_apto(pid):
        if pid not in cache:
            Xa, pja = X.copy(), pj.copy()
            for g in X.columns:
                if pja.at[pid, g] < 0.9:
                    otras = [c for c in X.columns if pja.at[pid, c] >= 0.9]
                    Xa.at[pid, g] = (X.at[pid, g] / pja.at[pid, g] * 0.95 if pja.at[pid, g] > 0.05
                                     else float(X.loc[pid, otras].mean()) if otras else X.at[pid, g])
                    pja.at[pid, g] = 0.95
            ev = transferencias.Evaluador(Xa, t["jugadores"], cfg, eo, pjuega=pja)
            cache[pid] = (ev, ev.evaluar(plantilla))
        return cache[pid]

    def si_apto(m):
        def f(pid):
            ev, (bv, br) = evaluador_apto(pid)
            sale, entra = transferencias._ids(m["sale"]), transferencias._ids(m["entra"])
            nueva = [entra[sale.index(x)] if x in sale else x for x in plantilla]
            v, r = ev.evaluar(nueva)
            return float((v - bv).sum() - lam * (r - br).sum() + m.get("dinero", 0.0))
        return f

    def cuando(m):
        return momento.evaluar(m, t["jugadores"], est, deadline, ahora, si_apto=si_apto(m) if m else None,
                               umbral=umbral)

    mejor = planes[0]
    primero = mejor["pasos"][0]
    decision = {
        "tipo": {0: "guardar", 1: "simple", 2: "doble"}[primero["n"]],
        "mov": mov(primero["mov"]) if primero["mov"] else None,
        "momento": cuando(primero["mov"]),
        "plan": plan_json(mejor), "planes": [plan_json(p) for p in planes[:6]],
    }
    # Riesgo frente al campo: jugadores muy poseídos que no tienes, ordenados por lo que el campo gana con ellos
    mios = set(plantilla)
    amen = []
    for pid in X.index:
        if pid in mios or eo.get(pid, 0) < 0.10:
            continue
        amen.append((float(eo[pid] * X.at[pid, gw_sig]), pid))
    amen.sort(reverse=True)
    riesgo = {"base": [r2(v) for v in busq["riesgo_base"]],
              "amenazas": [{"id": int(pid), "eo": r2(eo[pid], 3), "xp1": r2(X.at[pid, gw_sig]),
                            "campo": r2(v)} for v, pid in amen[:10]]}
    return {
        "meta": meta,
        "decision": decision,
        "transferencias": {"simples": [dict(mov(m), momento=cuando(m)) for m in busq["simples"][:30]],
                           "dobles": [dict(mov(m), momento=cuando(m)) for m in busq["dobles"][:20]],
                           "por_salida": {str(k): v for k, v in por_salida.items()}},
        "plantilla": {"ids": [int(i) for i in plantilla],
                      "venta": {str(k): v / 10 for k, v in est["venta"].items()},
                      "compra": {str(k): v / 10 for k, v in est["compra"].items() if k in plantilla},
                      "xi": [int(plantilla[i]) for i in xi], "banco": [int(plantilla[i]) for i in banco],
                      "capitan": int(plantilla[cap]), "vice": int(plantilla[vice]),
                      "valor_base": [r2(v) for v in busq["base"]]},
        "riesgo": riesgo,
        "chips": rchips,
        "calendario": calendario,
        "validacion": {"jornadas": valid, "capitania": auditoria},
        "jugadores": jugadores,
    }


def limpiar(o):
    """Convierte NaN/inf y tipos numpy a JSON válido."""
    if isinstance(o, dict):
        return {str(k): limpiar(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [limpiar(v) for v in o]
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating, float)):
        return None if not np.isfinite(o) else float(o)
    if isinstance(o, np.bool_):
        return bool(o)
    return o


def escribir(res, salida):
    res = limpiar(res)
    os.makedirs(os.path.join(salida, "db"), exist_ok=True)
    with open(os.path.join(salida, "resultados.json"), "w") as f:
        json.dump(res, f, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    docs = {
        "meta": {"meta": res["meta"], "decision": res["decision"]},
        "transferencias": res["transferencias"],
        "plantilla": res["plantilla"],
        "calendario": {"equipos": res["calendario"]},
        "validacion": res["validacion"],
        "chips": {"chips": res["chips"], "riesgo": res["riesgo"]},
    }
    jug = res["jugadores"]
    bloques = [jug[i:i + TAM_BLOQUE] for i in range(0, len(jug), TAM_BLOQUE)]
    docs["meta"]["meta"]["bloques_jugadores"] = len(bloques)
    for k, bl in enumerate(bloques):
        docs["jugadores-%d" % k] = {"lista": bl}
    for f in os.listdir(os.path.join(salida, "db")):
        os.remove(os.path.join(salida, "db", f))
    for k, d in docs.items():
        with open(os.path.join(salida, "db", k + ".json"), "w") as f:
            json.dump(d, f, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    tam = {k: os.path.getsize(os.path.join(salida, "db", k + ".json")) for k in docs}
    with open(os.path.join(salida, "db", "_indice.json"), "w") as f:
        json.dump({"generado": res["meta"]["generado"], "docs": tam}, f)
    print("Escrito:", {k: "%.0f KB" % (v / 1024) for k, v in tam.items()})


def horas_al_deadline(fuente):
    ev = pd.DataFrame(fuente.get("bootstrap-static/")["events"])
    ev["deadline"] = pd.to_datetime(ev["deadline_time"], utc=True)
    fut = ev[ev["deadline"] > pd.Timestamp.now(tz="UTC")].sort_values("deadline")
    if not len(fut):
        return None, None
    r = fut.iloc[0]
    return int(r["id"]), (r["deadline"] - pd.Timestamp.now(tz="UTC")).total_seconds() / 3600


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--local")
    ap.add_argument("--salida")
    ap.add_argument("--solo-cerca-deadline", nargs=2, type=float, metavar=("DESDE_H", "HASTA_H"),
                    help="corre solo si el próximo deadline está entre DESDE_H y HASTA_H horas")
    a = ap.parse_args()
    if a.solo_cerca_deadline:
        gw, h = horas_al_deadline(Fuente(local=a.local))
        lo, hi = a.solo_cerca_deadline
        if h is None or not (lo <= h <= hi):
            print("Próximo deadline (GW%s) en %s h: fuera de la ventana %.1f-%.1f h, no se recalcula."
                  % (gw, "?" if h is None else "%.1f" % h, lo, hi))
            raise SystemExit(0)
        print("Deadline de la GW%d en %.1f h: recalculando." % (gw, h))
    r = ejecutar(local=a.local, salida=a.salida)
    d = r["decision"]
    print("GW siguiente:", r["meta"]["gw_siguiente"], "| decisión:", d["tipo"], "| plan:", d["plan"]["total"])
