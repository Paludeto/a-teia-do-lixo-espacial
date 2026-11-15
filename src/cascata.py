"""Simulação de fragmentação e de reação em cadeia (Síndrome de Kessler).

Fragmentação
------------
O objeto "destruído" é propagado até o instante da ruptura; a cada fragmento soma-se um
impulso ``dv`` de direção isotrópica e módulo log-normal ao vetor velocidade. O estado
(r, v + dv) é convertido em elementos keplerianos, que inicializam um novo propagador SGP4.
Os fragmentos nascem, portanto, no ponto da ruptura e se espalham ao longo da órbita com o
tempo, como numa nuvem real de detritos.

Simplificações assumidas (suficientes para um estudo topológico, não para operação real):
  * elementos osculadores são usados como elementos médios do SGP4 (erro de alguns km);
  * a distribuição de ``dv`` é apenas inspirada no NASA Standard Breakup Model
    (mediana de ~80 m/s para fragmentos rastreáveis), sem modelar massa/área;
  * fragmentos com perigeu abaixo de 150 km (reentrada imediata) são descartados.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
from sgp4.api import Satrec, WGS72
from sgp4.ext import rv2coe

from conjuncoes import triagem

MU = 398600.4418
R_TERRA = 6378.137
JD_1949 = 2433281.5


def _perigeu_apogeu(sats: list[Satrec]) -> tuple[np.ndarray, np.ndarray]:
    """Altitudes de perigeu e apogeu (km) a partir dos elementos médios."""
    n = np.array([s.no_kozai for s in sats]) / 60.0          # rad/s
    e = np.array([s.ecco for s in sats])
    a = (MU / n ** 2) ** (1 / 3)
    return a * (1 - e) - R_TERRA, a * (1 + e) - R_TERRA


def fragmentar(pai: Satrec, jd: float, k: int, rng: np.random.Generator,
               dv_mediana: float = 0.08, dv_sigma: float = 0.6) -> list[Satrec]:
    """Gera até ``k`` fragmentos do objeto ``pai`` rompido no instante ``jd`` (dv em km/s)."""
    e, r, v = pai.sgp4(jd, 0.0)
    if e != 0:
        return []
    r, v = np.array(r), np.array(v)
    frags, tentativas = [], 0
    while len(frags) < k and tentativas < 5 * k:
        tentativas += 1
        u = rng.normal(size=3)
        u /= np.linalg.norm(u)
        dv = u * rng.lognormal(math.log(dv_mediana), dv_sigma)
        _, a, ecc, incl, raan, argp, _, m, *_ = rv2coe(tuple(r), tuple(v + dv), MU)
        if not all(map(math.isfinite, (a, ecc, incl, raan, argp, m))):
            continue
        if max(abs(raan), abs(argp), abs(m)) > 10 or not (0 < ecc < 0.3) or a <= 0:
            continue
        if a * (1 - ecc) - R_TERRA < 150 or a * (1 + ecc) - R_TERRA > 2500:
            continue
        n_rad_min = math.sqrt(MU / a ** 3) * 60.0
        s = Satrec()
        s.sgp4init(WGS72, "i", 90000 + len(frags), jd - JD_1949, pai.bstar, 0.0, 0.0,
                   ecc, argp, incl, m, n_rad_min, raan)
        frags.append(s)
    return frags


def conjuncoes_dos_fragmentos(sats: list[Satrec], frags: list[Satrec], jd: float, horas: float,
                              delta_d: float, dt: float = 20.0) -> pd.DataFrame:
    """Conjunções fragmento x objeto do catálogo. Colunas: frag, alvo, d_min, t_tca, v_rel."""
    if not frags:
        return pd.DataFrame(columns=["frag", "alvo", "d_min", "t_tca", "v_rel"])
    # filtro apogeu-perigeu: só entram objetos cuja faixa de altitude cruza a dos fragmentos
    pf, af = _perigeu_apogeu(frags)
    pc, ac = _perigeu_apogeu(sats)
    margem = delta_d + 30.0
    cand = np.flatnonzero((ac + margem >= pf.min()) & (pc - margem <= af.max()))
    sub = [sats[i] for i in cand]
    n = len(sub)
    foco = np.zeros(n + len(frags), dtype=bool)
    foco[n:] = True
    c = triagem(sub + frags, jd, horas, delta_d, dt=dt, foco=foco)
    c = c[(c["i"] < n) & (c["j"] >= n)]            # descarta pares fragmento-fragmento
    return pd.DataFrame({"frag": c["j"].to_numpy() - n, "alvo": cand[c["i"].to_numpy()],
                         "d_min": c["d_min"].to_numpy(), "t_tca": c["t_tca"].to_numpy(),
                         "v_rel": c["v_rel"].to_numpy()})


def cascata(sats: list[Satrec], semente: int, jd0: float, k: int, d_hit: float,
            geracoes: int, rng: np.random.Generator, horas: float = 24.0,
            v_min: float = 1.0, max_frag: int = 15000) -> pd.DataFrame:
    """Reação em cadeia em gerações de ``horas`` de duração.

    Geração 0: o objeto ``semente`` (índice em ``sats``) se rompe em ``k`` fragmentos.
    Em cada geração, todo objeto intacto do qual algum fragmento passe a menos de ``d_hit`` km
    (com velocidade relativa >= ``v_min`` km/s, i.e. impacto hiperveloz) é considerado
    atingido e se rompe em ``k`` fragmentos no início da geração seguinte. Os fragmentos de
    gerações anteriores continuam em órbita e seguem podendo atingir novos objetos.

    Devolve uma linha por geração: objetos atingidos, fragmentos em órbita, destruídos acumulados.
    """
    destruido = np.zeros(len(sats), dtype=bool)
    destruido[semente] = True
    frags = fragmentar(sats[semente], jd0, k, rng)
    novos = 1
    linhas = []
    for g in range(geracoes):
        jd = jd0 + g * horas / 24.0
        c = conjuncoes_dos_fragmentos(sats, frags, jd, horas, d_hit)
        c = c[(c["v_rel"] >= v_min) & ~destruido[c["alvo"].to_numpy()]]
        atingidos = np.unique(c["alvo"].to_numpy())
        linhas.append({"geracao": g + 1, "rupturas_ativas": novos, "fragmentos": len(frags),
                       "atingidos": len(atingidos),
                       "destruidos_acum": int(destruido.sum()) + len(atingidos)})
        destruido[atingidos] = True
        novos = len(atingidos)
        if novos == 0 or len(frags) + novos * k > max_frag:
            break
        jd_prox = jd0 + (g + 1) * horas / 24.0
        for a in atingidos:
            frags += fragmentar(sats[a], jd_prox, k, rng)
    return pd.DataFrame(linhas)
