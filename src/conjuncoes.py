"""Propagação SGP4 e triagem de conjunções (aproximações mínimas) entre pares de objetos.

Método
------
1. Todos os objetos são propagados com SGP4 (``sgp4.SatrecArray``, vetorizado em C++)
   em uma grade temporal de passo ``dt``.
2. Em cada instante, uma k-d tree devolve os pares a menos de
   ``R = delta_d + v_rel_max * dt / 2`` km. Como dois objetos em LEO se aproximam a no máximo
   ~16 km/s, qualquer par que chegue a menos de ``delta_d`` entre duas amostras está
   necessariamente dentro de ``R`` na amostra mais próxima: a triagem não perde conjunções.
3. Para cada par candidato, o movimento relativo é tratado como retilíneo no intervalo
   ``[-dt/2, +dt/2]`` em torno da amostra, e a distância mínima sai em forma fechada:
   ``t* = -(dr . dv) / |dv|^2`` e ``d_min = |dr + dv t*|``.
   (O erro da linearização vem só da aceleração *relativa* e fica na casa de dezenas de metros.)
4. Para cada par, guarda-se a menor distância em toda a janela, o instante (TCA) e a
   velocidade relativa.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from sgp4 import omm
from sgp4.api import Satrec, SatrecArray, WGS72

V_REL_MAX = 16.5  # km/s, limite superior da velocidade relativa em LEO

_CAMPOS_OMM = ["OBJECT_NAME", "OBJECT_ID", "EPOCH", "MEAN_MOTION", "ECCENTRICITY", "INCLINATION",
               "RA_OF_ASC_NODE", "ARG_OF_PERICENTER", "MEAN_ANOMALY", "EPHEMERIS_TYPE",
               "CLASSIFICATION_TYPE", "NORAD_CAT_ID", "ELEMENT_SET_NO", "REV_AT_EPOCH", "BSTAR",
               "MEAN_MOTION_DOT", "MEAN_MOTION_DDOT"]


def satrecs_do_catalogo(cat: pd.DataFrame) -> list[Satrec]:
    """Cria um objeto SGP4 por linha do catálogo (colunas OMM originais do CelesTrak)."""
    ren = {"nome": "OBJECT_NAME", "norad": "NORAD_CAT_ID", "inclinacao_deg": "INCLINATION",
           "excentricidade": "ECCENTRICITY", "raan_deg": "RA_OF_ASC_NODE"}
    df = cat.rename(columns=ren)[_CAMPOS_OMM].fillna("").astype(str)
    sats = []
    for campos in df.to_dict("records"):
        s = Satrec()
        omm.initialize(s, campos)
        sats.append(s)
    return sats


def grade_temporal(jd0: float, horas: float, dt: float) -> np.ndarray:
    """Segundos desde ``jd0`` de cada amostra."""
    return np.arange(0.0, horas * 3600.0 + 1e-9, dt)


def triagem(sats: list[Satrec], jd0: float, horas: float, delta_d: float, dt: float = 20.0,
            foco: np.ndarray | None = None, bloco: int = 16, progresso: bool = False) -> pd.DataFrame:
    """Aproximações mínimas < ``delta_d`` km entre pares, na janela ``[jd0, jd0 + horas]``.

    ``foco``: máscara booleana opcional; se dada, só são avaliados pares com pelo menos um
    objeto em foco (usado na simulação de fragmentação: fragmentos x catálogo).

    Retorna um DataFrame com colunas ``i, j`` (índices em ``sats``, i < j), ``d_min`` (km),
    ``t_tca`` (s desde jd0) e ``v_rel`` (km/s), uma linha por par.
    """
    arr = SatrecArray(sats)
    ts = grade_temporal(jd0, horas, dt)
    raio = delta_d + V_REL_MAX * dt / 2.0
    meio = dt / 2.0
    acc = []
    idx_foco = np.flatnonzero(foco) if foco is not None else None

    for ini in range(0, len(ts), bloco):
        tb = ts[ini:ini + bloco]
        jd = np.full(len(tb), jd0)
        fr = tb / 86400.0
        e, r, v = arr.sgp4(jd, fr)                      # (n_sat, n_t, 3)
        for k in range(len(tb)):
            ok = (e[:, k] == 0) & np.isfinite(r[:, k, 0])
            ids = np.flatnonzero(ok)
            rk, vk = r[ids, k], v[ids, k]
            if idx_foco is None:
                pares = cKDTree(rk).query_pairs(raio, output_type="ndarray")
                a, b = pares[:, 0], pares[:, 1]
            else:
                mf = np.flatnonzero(ok[idx_foco])        # fragmentos válidos (posição em idx_foco)
                if len(mf) == 0:
                    continue
                pos_f = np.searchsorted(ids, idx_foco[mf])
                sp = cKDTree(rk[pos_f]).sparse_distance_matrix(cKDTree(rk), raio,
                                                               output_type="ndarray")
                a, b = pos_f[sp["i"]], sp["j"]
                m = a != b
                a, b = a[m], b[m]
            if len(a) == 0:
                continue
            dr = rk[b] - rk[a]
            dv = vk[b] - vk[a]
            dv2 = np.einsum("ij,ij->i", dv, dv)
            tca = np.where(dv2 > 1e-12, -np.einsum("ij,ij->i", dr, dv) / np.maximum(dv2, 1e-12), 0.0)
            tca = np.clip(tca, -meio, meio)
            d = np.linalg.norm(dr + dv * tca[:, None], axis=1)
            m = d < delta_d
            if m.any():
                gi, gj = ids[a[m]], ids[b[m]]
                acc.append(np.column_stack([np.minimum(gi, gj), np.maximum(gi, gj),
                                            d[m], tb[k] + tca[m], np.sqrt(dv2[m])]))
        if progresso and (ini // bloco) % 20 == 0:
            print(f"  {100 * ini / len(ts):5.1f}%  candidatos acumulados: {sum(len(x) for x in acc)}",
                  flush=True)

    cols = ["i", "j", "d_min", "t_tca", "v_rel"]
    if not acc:
        return pd.DataFrame(columns=cols)
    df = pd.DataFrame(np.vstack(acc), columns=cols)
    df[["i", "j"]] = df[["i", "j"]].astype(int)
    df = df.loc[df.groupby(["i", "j"])["d_min"].idxmin()].reset_index(drop=True)
    return df
