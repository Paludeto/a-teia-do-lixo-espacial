"""Propagação SGP4 e triagem de conjunções (aproximações mínimas entre pares de objetos).

Método:
1. Todos os objetos são propagados com SGP4 numa grade de tempo de passo ``dt``.
2. Em cada instante, uma k-d tree devolve os pares a menos de ``delta_d + V_REL_MAX * dt / 2``.
   Como nenhum par em LEO se aproxima a mais de ~16,5 km/s, nenhuma conjunção é perdida.
3. Perto de cada amostra o movimento relativo é tratado como retilíneo, e a distância mínima
   sai em forma fechada:  t* = -(dr . dv) / |dv|^2   e   d_min = |dr + dv t*|.
4. Para cada par fica a menor distância da janela, o instante (TCA) e a velocidade relativa.
"""
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from sgp4 import omm
from sgp4.api import Satrec, SatrecArray

V_REL_MAX = 16.5  # km/s

CAMPOS_OMM = ["OBJECT_NAME", "OBJECT_ID", "EPOCH", "MEAN_MOTION", "ECCENTRICITY", "INCLINATION",
              "RA_OF_ASC_NODE", "ARG_OF_PERICENTER", "MEAN_ANOMALY", "EPHEMERIS_TYPE",
              "CLASSIFICATION_TYPE", "NORAD_CAT_ID", "ELEMENT_SET_NO", "REV_AT_EPOCH", "BSTAR",
              "MEAN_MOTION_DOT", "MEAN_MOTION_DDOT"]


def satrecs_do_catalogo(cat):
    """Um propagador SGP4 por linha do catálogo (usa as colunas OMM originais do CelesTrak)."""
    sats = []
    for campos in cat[CAMPOS_OMM].fillna("").astype(str).to_dict("records"):
        s = Satrec()
        omm.initialize(s, campos)
        sats.append(s)
    return sats


def triagem(sats, jd0, horas, delta_d, dt=20.0, progresso=False):
    """Pares (i, j) que passam a menos de ``delta_d`` km um do outro na janela de ``horas``.

    Retorna um DataFrame com colunas i, j (índices em ``sats``), d_min (km), t_tca (s) e v_rel (km/s).
    """
    todos = SatrecArray(sats)
    tempos = np.arange(0.0, horas * 3600.0 + 1e-9, dt)
    raio = delta_d + V_REL_MAX * dt / 2
    encontros = []

    for ini in range(0, len(tempos), 16):           # propaga 16 instantes por vez
        bloco = tempos[ini:ini + 16]
        erro, r, v = todos.sgp4(np.full(len(bloco), jd0), bloco / 86400.0)
        for k, t in enumerate(bloco):
            ids = np.flatnonzero((erro[:, k] == 0) & np.isfinite(r[:, k, 0]))
            rk, vk = r[ids, k], v[ids, k]
            pares = cKDTree(rk).query_pairs(raio, output_type="ndarray")
            if len(pares) == 0:
                continue
            a, b = pares[:, 0], pares[:, 1]
            dr, dv = rk[b] - rk[a], vk[b] - vk[a]
            dv2 = (dv * dv).sum(axis=1)
            t_min = -(dr * dv).sum(axis=1) / np.maximum(dv2, 1e-12)
            t_min = np.clip(t_min, -dt / 2, dt / 2)
            d = np.linalg.norm(dr + dv * t_min[:, None], axis=1)
            ok = d < delta_d
            encontros.append(np.column_stack([ids[a[ok]], ids[b[ok]], d[ok],
                                              t + t_min[ok], np.sqrt(dv2[ok])]))
        if progresso and ini % 800 == 0:
            print(f"  {100 * ini / len(tempos):5.1f}%", flush=True)

    df = pd.DataFrame(np.vstack(encontros) if encontros else np.empty((0, 5)),
                      columns=["i", "j", "d_min", "t_tca", "v_rel"])
    df[["i", "j"]] = df[["i", "j"]].astype(int)
    # um registro por par: a aproximação mais próxima da janela
    return df.loc[df.groupby(["i", "j"])["d_min"].idxmin()].reset_index(drop=True)
