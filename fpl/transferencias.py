"""Tu plantilla, precios de venta, transferencias libres y búsqueda de movimientos."""
import itertools

import numpy as np
import pandas as pd

MIN_POS = {"GKP": 1, "DEF": 3, "MID": 2, "FWD": 1}
MAX_POS = {"GKP": 1, "DEF": 5, "MID": 5, "FWD": 3}
CUPO = {"GKP": 2, "DEF": 5, "MID": 5, "FWD": 3}


# ---------------------------------------------------------------- estado de tu equipo

def estado_equipo(fuente, team_id, t, gw_actual, gw_siguiente):
    entrada = fuente.get("entry/%d/" % team_id)
    hist = fuente.get("entry/%d/history/" % team_id)
    transfers = pd.DataFrame(fuente.get("entry/%d/transfers/" % team_id))
    chips = pd.DataFrame(hist.get("chips", []))
    fh_gws = set(chips.loc[chips["name"] == "freehit", "event"]) if len(chips) else set()

    picks = fuente.get("entry/%d/event/%d/picks/" % (team_id, gw_actual))
    plantilla = [p["element"] for p in picks["picks"]]
    banco = picks["entry_history"]["bank"]
    # Si juegas un Free Hit en la GW actual, la plantilla "real" es la de la GW anterior
    if gw_actual in fh_gws and gw_actual > 1:
        prev = fuente.get("entry/%d/event/%d/picks/" % (team_id, gw_actual - 1))
        plantilla = [p["element"] for p in prev["picks"]]
        banco = prev["entry_history"]["bank"]

    # Transferencias ya hechas para la siguiente jornada (antes del deadline)
    pendientes = transfers[transfers["event"] == gw_siguiente] if len(transfers) else transfers
    for _, tr in pendientes.sort_values("time").iterrows() if len(pendientes) else []:
        if tr["element_out"] in plantilla:
            plantilla[plantilla.index(tr["element_out"])] = tr["element_in"]
            banco += tr["element_out_cost"] - tr["element_in_cost"]

    # Precio de compra: última vez que entró (ignorando Free Hit); si no, precio al crear el equipo
    validas = transfers[~transfers["event"].isin(fh_gws)] if len(transfers) else transfers
    compra = {}
    if len(validas):
        for _, tr in validas.sort_values("time").iterrows():
            compra[tr["element_in"]] = tr["element_in_cost"]
    inicio = entrada.get("started_event") or 1
    ahora = t["jugadores"].set_index("id")["now_cost"]
    venta = {}
    for e in plantilla:
        if e not in compra:
            try:
                es = fuente.get("element-summary/%d/" % e)
                h = [x for x in es.get("history", []) if x.get("round", 0) >= inicio]
                compra[e] = h[0]["value"] if h else int(ahora.get(e, 0))
            except Exception:
                compra[e] = int(ahora.get(e, 0))
        p0, p1 = int(compra[e]), int(ahora.get(e, compra[e]))
        venta[e] = p0 + (p1 - p0) // 2 if p1 > p0 else p1

    # Transferencias libres (estimación con las reglas actuales: +1 por jornada, máximo 5)
    ft = 1
    filas_h = sorted(hist.get("current", []), key=lambda x: x["event"])
    chip_gw = {int(r["event"]): r["name"] for _, r in chips.iterrows()} if len(chips) else {}
    for h in filas_h:
        g = h["event"]
        if g <= inicio:
            ft = 1
            continue
        if g > gw_actual:
            break
        if chip_gw.get(g) in ("wildcard", "freehit"):
            # Las libres guardadas se conservan, pero esa jornada no suma una más (ejemplo oficial de FPL:
            # 4 guardadas antes del Free Hit de la GW29 -> 4 en la GW30).
            continue
        else:
            ft = min(5, max(ft - h["event_transfers"], 0) + 1)
    ft = max(0, ft - len(pendientes))

    return {
        "entrada": entrada, "historial": filas_h, "chips": chips.to_dict("records") if len(chips) else [],
        "plantilla": plantilla, "banco": int(banco), "venta": venta, "compra": compra,
        "ft_estimadas": int(ft), "pendientes": pendientes.to_dict("records") if len(pendientes) else [],
        "picks_actual": picks,
    }


# ---------------------------------------------------------------- alineación óptima

def mejor_xi(xp, pos):
    """xp: puntos de los 15 en una jornada; pos: posiciones. Devuelve (índices XI, capitán, valor)."""
    orden = np.argsort(-xp)
    elegidos, cuenta = [], {k: 0 for k in MIN_POS}
    for p in MIN_POS:  # mínimos por posición
        for i in orden:
            if pos[i] == p and cuenta[p] < MIN_POS[p]:
                elegidos.append(i)
                cuenta[p] += 1
    for i in orden:  # resto, respetando máximos
        if len(elegidos) == 11:
            break
        if i not in elegidos and cuenta[pos[i]] < MAX_POS[pos[i]]:
            elegidos.append(i)
            cuenta[pos[i]] += 1
    cap = max(elegidos, key=lambda i: xp[i])
    return elegidos, cap, float(xp[elegidos].sum() + xp[cap])


# Varianza de los puntos de una jornada ≈ razón × puntos esperados (medido en 2025-26 con titulares)
RAZON_VARIANZA = {"GKP": 2.2, "DEF": 2.8, "MID": 2.4, "FWD": 3.1}


def _al_menos(ausencias):
    """P(al menos r ausentes) para r = 0..n, con ausencias independientes."""
    dp = [1.0] + [0.0] * len(ausencias)
    for a in ausencias:
        dp = [dp[r] * (1 - a) + (dp[r - 1] * a if r else 0.0) for r in range(len(dp))]
    return [float(sum(dp[r:])) for r in range(len(dp))]


def elegir_capitan(xp, xi, ids, pos, eo, lam_cap):
    """Capitán y vice entre los titulares: puntos esperados menos lam_cap × riesgo frente al campo.

    Riesgo de la jornada = desviación típica de (tus puntos − los del campo), con multiplicador 2 para el
    capitán, 1 para el resto del XI y la propiedad efectiva (eo, ya incluye a quienes lo capitanean) del campo.
    Con lam_cap = 0 es simplemente el de más puntos esperados."""
    xp = np.asarray(xp, dtype=float)
    var = np.array([RAZON_VARIANZA.get(p, 2.5) for p in pos]) * xp.clip(min=0)
    e = np.array([float(eo.get(i, 0.0)) for i in ids])
    base = np.zeros(len(ids))
    base[list(xi)] = 1
    puntaje = {}
    for c in xi:
        m = base.copy()
        m[c] = 2
        riesgo = np.sqrt(((m - e) ** 2 * var).sum())
        puntaje[c] = xp[c] - lam_cap * riesgo
    orden = sorted(xi, key=lambda c: -puntaje[c])
    return orden[0], orden[1], puntaje


class Evaluador:
    """Valor esperado y riesgo frente al campo de una plantilla, desde la columna `desde` del horizonte.

    Riesgo: desviación típica de (tus puntos − puntos del campo). Cada jugador aporta
    (multiplicador_tuyo − propiedad_efectiva)² × varianza. No tener a alguien muy poseído suma riesgo;
    tenerlo lo neutraliza."""

    def __init__(self, matriz, jugadores, cfg, eo, desde=0, pjuega=None):
        j = jugadores.set_index("id")
        H = matriz.shape[1]
        self.pesos = np.power(cfg["horizonte"]["descuento"], np.arange(H))[desde:]
        self.arr = matriz.values[:, desde:]
        self.fila = {e: k for k, e in enumerate(matriz.index)}
        self.pos_de = j["pos"].to_dict()
        self.club = j["team"].to_dict()
        self.precio = j["now_cost"].to_dict()
        self.status = j["status"].to_dict()
        self.eo = eo.reindex(matriz.index).fillna(0).values
        razon = np.array([RAZON_VARIANZA.get(self.pos_de.get(e), 2.5) for e in matriz.index])
        self.var = self.arr.clip(min=0) * razon[:, None]
        self.C = (self.eo[:, None] ** 2 * self.var).sum(axis=0)
        self.lam = cfg["decision"].get("aversion_riesgo", 0.0)
        self.valor_dinero = cfg["decision"].get("valor_dinero", 0.0)
        self.index = matriz.index
        # Valor de la banca: un suplente suma cuando falta un titular. Con la probabilidad de jugar de cada
        # titular se calcula la de que entre el 1.º, 2.º y 3.º suplente de campo, y el portero suplente.
        self.banca = bool(cfg["decision"].get("valor_banca", False)) and pjuega is not None
        if self.banca:
            self.pj = pjuega.reindex(index=matriz.index, columns=matriz.columns).fillna(0.0).values[:, desde:]

    def evaluar(self, ids):
        filas = [self.fila[i] for i in ids]
        M = self.arr[filas]
        pos = [self.pos_de[i] for i in ids]
        eo = self.eo[filas]
        val = np.zeros(M.shape[1])
        rie = np.zeros(M.shape[1])
        for k in range(M.shape[1]):
            xi, cap, v = mejor_xi(M[:, k], pos)
            m = np.zeros(len(ids))
            m[xi] = 1
            m[cap] = 2
            if self.banca:
                pj = self.pj[filas, k]
                banca = [i for i in range(len(ids)) if i not in set(xi)]
                aus_campo = [1 - pj[i] for i in xi if pos[i] != "GKP"]
                aus_gk = [1 - pj[i] for i in xi if pos[i] == "GKP"]
                prob = _al_menos(aus_campo)
                campo = sorted([i for i in banca if pos[i] != "GKP"], key=lambda i: -M[i, k])
                for r, i in enumerate(campo):
                    m[i] = prob[r + 1] if r + 1 < len(prob) else 0.0
                for i in banca:
                    if pos[i] == "GKP":
                        m[i] = aus_gk[0] if aus_gk else 0.0
                v = v + float((m[banca] * M[banca, k]).sum())
            val[k] = v
            r2 = self.C[k] + (((m - eo) ** 2 - eo ** 2) * self.var[filas, k]).sum()
            rie[k] = np.sqrt(max(r2, 0))
        return val * self.pesos, rie * self.pesos


def buscar(ev, plantilla, banco, venta, cfg, n_cand=None, dobles=True, aj=None):
    """Todas las transferencias simples y las dobles entre los mejores candidatos por posición.

    aj: ajustes manuales. Nunca vende a los de `no_vender` ni compra a los de `no_comprar`;
    los de `comprar` siempre entran en la lista de candidatos de los cambios dobles."""
    aj = aj or {}
    no_v, no_c = set(aj.get("no_vender", [])), set(aj.get("no_comprar", []))
    H = len(ev.pesos)
    base_v, base_r = ev.evaluar(plantilla)
    disponibles = [e for e in ev.index if ev.status.get(e) != "u" and e not in set(plantilla) and e not in no_c]
    tot = {e: float((ev.arr[ev.fila[e]] * ev.pesos).sum()) for e in disponibles}

    def clubes(ids):
        c = {}
        for i in ids:
            c[ev.club[i]] = c.get(ev.club[i], 0) + 1
        return c

    def neto(nueva):
        v, r = ev.evaluar(nueva)
        dv, dr = v - base_v, r - base_r
        return dv, dr, float(dv.sum() - ev.lam * dr.sum())

    # Valor del dinero como opción: lo que vale tener más banco es el mejor cambio que ese dinero permite
    # y que sin él no alcanza. Se calcula una vez, con los mejores candidatos de cada posición, y se cuenta
    # una fracción porque usarlo exige otra transferencia más adelante.
    d_cfg = cfg["decision"]
    modo = d_cfg.get("modo_dinero", "opcion")
    f_op = d_cfg.get("factor_opcion_dinero", 0.5)
    opciones = []
    if modo == "opcion":
        k_op = d_cfg.get("candidatos_opcion_dinero", 25)
        top_op = {p: sorted([e for e in disponibles if ev.pos_de[e] == p], key=lambda e: -tot[e])[:k_op]
                  for p in CUPO}
        for s_ in plantilla:
            if s_ in no_v:
                continue
            resto = [x for x in plantilla if x != s_]
            cr = clubes(resto)
            for e_ in top_op[ev.pos_de[s_]]:
                if cr.get(ev.club[e_], 0) >= 3:
                    continue
                g = neto(resto + [e_])[2]
                if g > 0:
                    opciones.append((ev.precio[e_] - venta[s_], g, s_, e_))
        opciones.sort()

    def opcion(b, fuera_s, fuera_e):
        mejor = 0.0
        for nec, g, s_, e_ in opciones:
            if nec > b:
                break
            if g > mejor and s_ not in fuera_s and e_ not in fuera_e:
                mejor = g
        return mejor

    def valor_dinero(bf, sale, entra):
        if modo != "opcion":
            return ev.valor_dinero * (bf - banco) / 10.0
        fs, fe = set(_ids(sale)), set(_ids(entra))
        return f_op * (opcion(bf, fs, fe) - opcion(banco, fs, fe))

    def registro(nueva, sale, entra, bf):
        dv, dr, _ = neto(nueva)
        out = {"sale": sale, "entra": entra, "banco_final": int(bf),
               "h1": float(dv[:1].sum()), "h3": float(dv[:3].sum()), "hT": float(dv.sum()),
               "riesgo": float(dr.sum()), "riesgo1": float(dr[:1].sum())}
        out["dinero"] = float(valor_dinero(bf, sale, entra))
        out["puntaje"] = out["hT"] - ev.lam * out["riesgo"] + out["dinero"]
        return out

    simples = []
    for sale in plantilla:
        if sale in no_v:
            continue
        p = ev.pos_de[sale]
        presupuesto = banco + venta[sale]
        resto = [x for x in plantilla if x != sale]
        cr = clubes(resto)
        for entra in disponibles:
            if ev.pos_de[entra] != p or ev.precio[entra] > presupuesto or cr.get(ev.club[entra], 0) >= 3:
                continue
            simples.append(registro(resto + [entra], sale, entra, presupuesto - ev.precio[entra]))
    simples.sort(key=lambda d: -d["puntaje"])

    lista_d = []
    if dobles:
        n_cand = n_cand or cfg["decision"]["candidatos_por_posicion"]
        top = {}
        for p in CUPO:
            cand = sorted([e for e in disponibles if ev.pos_de[e] == p], key=lambda e: -tot[e])
            top[p] = cand[:n_cand] + [e for e in aj.get("comprar", [])
                                      if e in tot and ev.pos_de[e] == p and e not in cand[:n_cand]]
        for s1, s2 in itertools.combinations([x for x in plantilla if x not in no_v], 2):
            presupuesto = banco + venta[s1] + venta[s2]
            resto = [x for x in plantilla if x not in (s1, s2)]
            cr = clubes(resto)
            for e1 in top[ev.pos_de[s1]]:
                for e2 in top[ev.pos_de[s2]]:
                    if e1 == e2 or ev.precio[e1] + ev.precio[e2] > presupuesto:
                        continue
                    if ev.pos_de[s1] == ev.pos_de[s2] and e1 > e2:
                        continue
                    c = dict(cr)
                    ok = True
                    for e in (e1, e2):
                        c[ev.club[e]] = c.get(ev.club[e], 0) + 1
                        ok = ok and c[ev.club[e]] <= 3
                    if ok:
                        lista_d.append(registro(resto + [e1, e2], [s1, s2], [e1, e2],
                                                presupuesto - ev.precio[e1] - ev.precio[e2]))
        lista_d.sort(key=lambda d: -d["puntaje"])
    return {"simples": simples, "dobles": lista_d, "base": base_v.tolist(), "riesgo_base": base_r.tolist()}


def aplicar(plantilla, banco, venta, mov, ev):
    sale =mov["sale"] if isinstance(mov["sale"], list) else [mov["sale"]]
    entra = mov["entra"] if isinstance(mov["entra"], list) else [mov["entra"]]
    nueva = list(plantilla)
    v = dict(venta)
    for s, e in zip(sale, entra):
        nueva[nueva.index(s)] = e
        banco += venta[s] - ev.precio[e]
        v[e] = ev.precio[e]
    return nueva, banco, v


def _ids(x):
    return x if isinstance(x, list) else [x]


def planificar(matriz, jugadores, cfg, eo, estado, ft, busq_ahora, aj=None, pjuega=None):
    """Compara planes de 2 semanas usando solo transferencias libres (o con golpes, si se permiten).

    Valor de un plan = ganancia esta semana + ganancia la próxima (sobre la plantilla resultante)
    + valor de las transferencias libres que quedan guardadas al final.
    Si hay jugadores en `comprar` o `vender`, solo se devuelven planes que los cumplen en 2 semanas;
    el segundo valor devuelto es el mejor plan sin esas obligaciones, para mostrar lo que cuestan."""
    aj = aj or {}
    d = cfg["decision"]
    golpes_ok = d.get("permitir_golpes", False)
    v_ft = d["umbral_transferencia_libre"]
    ev2 = Evaluador(matriz, jugadores, cfg, eo, desde=1, pjuega=pjuega)
    ev1 = Evaluador(matriz, jugadores, cfg, eo, desde=0, pjuega=pjuega)
    plantilla, banco, venta = list(estado["plantilla"]), estado["banco"], dict(estado["venta"])
    o_in = {e for e in aj.get("comprar", []) if e not in plantilla}
    o_out = {e for e in aj.get("vender", []) if e in plantilla}

    def toca(m, pend_in, pend_out):
        return bool(set(_ids(m["entra"])) & pend_in or set(_ids(m["sale"])) & pend_out)

    def coste(n, libres):
        golpes = max(0, n - libres)
        return 4 * golpes + golpes * d["margen_golpe"], golpes

    def max_mov(libres):
        return 2 if golpes_ok else min(2, libres)

    def elegir(b, n, pend_in, pend_out, cuantos):
        lista = b["simples"] if n == 1 else b["dobles"]
        out = lista[:cuantos]
        if pend_in or pend_out:
            out += [m for m in lista if toca(m, pend_in, pend_out)][:3]
        vistos, res = set(), []
        for m in out:
            k = (str(m["sale"]), str(m["entra"]))
            if k not in vistos:
                vistos.add(k)
                res.append(m)
        return res

    primeras = [(0, None)]
    if max_mov(ft) >= 1:
        primeras += [(1, m) for m in elegir(busq_ahora, 1, o_in, o_out, 6)]
    if max_mov(ft) >= 2:
        primeras += [(2, m) for m in elegir(busq_ahora, 2, o_in, o_out, 4)]

    planes = []
    for n1, m1 in primeras:
        c1, g1 = coste(n1, ft)
        if m1 is None:
            p1, b1, v1, val1 = plantilla, banco, venta, 0.0
        else:
            p1, b1, v1 = aplicar(plantilla, banco, venta, m1, ev1)
            val1 = m1["puntaje"]
        pend_in = {e for e in o_in if e not in p1}
        pend_out = {e for e in o_out if e in p1}
        ft2 = min(5, max(ft - n1, 0) + 1)
        b2 = buscar(ev2, p1, b1, v1, cfg, n_cand=10, dobles=max_mov(ft2) >= 2, aj=aj)
        segundas = [(0, None)]
        if max_mov(ft2) >= 1:
            segundas += [(1, m) for m in elegir(b2, 1, pend_in, pend_out, 1)]
        if max_mov(ft2) >= 2:
            segundas += [(2, m) for m in elegir(b2, 2, pend_in, pend_out, 1)]
        for n2, m2 in segundas:
            c2, g2 = coste(n2, ft2)
            ft3 = min(5, max(ft2 - n2, 0) + 1)
            val2 = m2["puntaje"] if m2 else 0.0
            total = val1 - c1 + val2 - c2 + v_ft * (ft3 - 1)
            final = set(p1)
            if m2:
                final = (final - set(_ids(m2["sale"]))) | set(_ids(m2["entra"]))
            cumple = o_in <= final and not (o_out & final)
            planes.append({"total": float(total), "ft_final": ft3, "golpes": g1 + g2, "cumple": cumple,
                           "pasos": [{"n": n1, "mov": m1, "valor": float(val1 - c1)},
                                     {"n": n2, "mov": m2, "valor": float(val2 - c2), "ft": ft2}]})
    planes.sort(key=lambda p: -p["total"])
    libre = planes[0] if planes else None
    if o_in or o_out:
        validos = [p for p in planes if p["cumple"]]
        if validos:
            planes = validos
    # quitar planes repetidos para mostrar alternativas distintas
    vistos, unicos = set(), []
    for p in planes:
        clave = (p["pasos"][0]["n"], str(p["pasos"][0]["mov"] and p["pasos"][0]["mov"]["entra"]),
                 p["pasos"][1]["n"], str(p["pasos"][1]["mov"] and p["pasos"][1]["mov"]["entra"]))
        if clave not in vistos:
            vistos.add(clave)
            unicos.append(p)
    return unicos, libre
