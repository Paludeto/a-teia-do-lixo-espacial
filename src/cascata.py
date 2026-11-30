"""Simulação de fragmentação e de reação em cadeia (Síndrome de Kessler).

Fragmentação: o objeto rompido é propagado até o instante da ruptura e cada fragmento recebe
um impulso ``dv`` de direção aleatória e módulo log-normal (mediana de 80 m/s, inspirado no
NASA Standard Breakup Model). O novo estado (r, v + dv) vira elementos keplerianos, que iniciam
um novo propagador SGP4. Fragmentos que reentrariam logo (perigeu < 150 km) são descartados.
"""
import math

import numpy as np
import pandas as pd
from sgp4.api import Satrec, WGS72
from sgp4.ext import rv2coe

from conjuncoes import triagem

MU = 398600.4418
R_TERRA = 6378.137
JD_1949 = 2433281.5   # época de referência usada pelo sgp4init


def perigeu_apogeu(sats):
    n = np.array([s.no_kozai for s in sats]) / 60.0          # rad/s
    e = np.array([s.ecco for s in sats])
    a = (MU / n ** 2) ** (1 / 3)
    return a * (1 - e) - R_TERRA, a * (1 + e) - R_TERRA


def fragmentar(pai, jd, k, rng, dv_mediana=0.08, dv_sigma=0.6):
    """Gera até ``k`` fragmentos do objeto ``pai`` rompido no instante ``jd`` (dv em km/s)."""
    erro, r, v = pai.sgp4(jd, 0.0)
    if erro != 0:
        return []
    r, v = np.array(r), np.array(v)
    frags = []
    for _ in range(5 * k):                               # algumas tentativas são descartadas
        if len(frags) == k:
            break
        direcao = rng.normal(size=3)
        direcao /= np.linalg.norm(direcao)
        dv = direcao * rng.lognormal(math.log(dv_mediana), dv_sigma)
        _, a, ecc, incl, raan, argp, _, m, *_ = rv2coe(tuple(r), tuple(v + dv), MU)
        valores = (a, ecc, incl, raan, argp, m)
        if not all(map(math.isfinite, valores)) or max(abs(raan), abs(argp), abs(m)) > 10:
            continue
        if not (0 < ecc < 0.3) or a <= 0:
            continue
        if a * (1 - ecc) - R_TERRA < 150 or a * (1 + ecc) - R_TERRA > 2500:
            continue
        s = Satrec()
        s.sgp4init(WGS72, "i", 90000 + len(frags), jd - JD_1949, pai.bstar, 0.0, 0.0,
                   ecc, argp, incl, m, math.sqrt(MU / a ** 3) * 60.0, raan)
        frags.append(s)
    return frags


def conjuncoes_dos_fragmentos(sats, frags, jd, horas, delta_d):
    """Conjunções fragmento x objeto do catálogo. Colunas: frag, alvo, d_min, t_tca, v_rel."""
    if not frags:
        return pd.DataFrame(columns=["frag", "alvo", "d_min", "t_tca", "v_rel"])
    # só entram objetos cuja faixa de altitude cruza a dos fragmentos (acelera a triagem)
    pf, af = perigeu_apogeu(frags)
    pc, ac = perigeu_apogeu(sats)
    margem = delta_d + 30.0
    cand = np.flatnonzero((ac + margem >= pf.min()) & (pc - margem <= af.max()))
    n = len(cand)
    c = triagem([sats[i] for i in cand] + frags, jd, horas, delta_d)
    c = c[(c["i"] < n) & (c["j"] >= n)]                  # pares catálogo x fragmento
    return pd.DataFrame({"frag": c["j"].to_numpy() - n, "alvo": cand[c["i"].to_numpy()],
                         "d_min": c["d_min"].to_numpy(), "t_tca": c["t_tca"].to_numpy(),
                         "v_rel": c["v_rel"].to_numpy()})


def cascata(sats, semente, jd0, k, d_hit, geracoes, rng, v_min=1.0, max_frag=15000):
    """Reação em cadeia em gerações de 1 dia.

    O objeto ``semente`` se rompe em ``k`` fragmentos. A cada geração, todo objeto intacto do
    qual algum fragmento passe a menos de ``d_hit`` km com v_rel >= ``v_min`` é atingido e se
    rompe em ``k`` fragmentos no dia seguinte. Fragmentos antigos continuam em órbita.
    """
    destruido = np.zeros(len(sats), dtype=bool)
    destruido[semente] = True
    frags = fragmentar(sats[semente], jd0, k, rng)
    novos = 1
    linhas = []
    for g in range(geracoes):
        c = conjuncoes_dos_fragmentos(sats, frags, jd0 + g, 24.0, d_hit)
        c = c[(c["v_rel"] >= v_min) & ~destruido[c["alvo"].to_numpy()]]
        atingidos = np.unique(c["alvo"].to_numpy())
        linhas.append({"geracao": g + 1, "rupturas_ativas": novos, "fragmentos": len(frags),
                       "atingidos": len(atingidos),
                       "destruidos_acum": int(destruido.sum()) + len(atingidos)})
        destruido[atingidos] = True
        novos = len(atingidos)
        if novos == 0 or len(frags) + novos * k > max_frag:
            break
        for alvo in atingidos:
            frags += fragmentar(sats[alvo], jd0 + g + 1, k, rng)
    return pd.DataFrame(linhas)
