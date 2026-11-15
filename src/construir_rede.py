"""Pipeline de construção da rede: coleta -> catálogo LEO -> triagem de conjunções -> CSVs.

Uso:  python src/construir_rede.py

Gera em ``data/processed``:
  * ``nos.csv``      um objeto por linha, com elementos orbitais e metadados;
  * ``conjuncoes.csv`` todos os pares com aproximação mínima < DELTA_D_MAX na janela.

A rede analisada no relatório usa o subconjunto com ``d_min < 5 km``; guardar até 10 km
permite estudar a sensibilidade ao limiar sem refazer a propagação.
"""
from __future__ import annotations

import time
from pathlib import Path

import pandas as pd
from sgp4.api import jday

from coleta import baixar_tudo, montar_catalogo
from conjuncoes import satrecs_do_catalogo, triagem

RAIZ = Path(__file__).resolve().parents[1]
PROC = RAIZ / "data" / "processed"

# ---- parâmetros do experimento -------------------------------------------------------------
EPOCA_REF = pd.Timestamp("2026-11-14 12:00:00")   # início da janela (UTC)
JANELA_H = 24.0                                   # duração da janela
DT = 20.0                                         # passo da grade temporal (s)
DELTA_D_MAX = 10.0                                # maior limiar armazenado (km)


def jd_ref() -> float:
    t = EPOCA_REF
    jd, fr = jday(t.year, t.month, t.day, t.hour, t.minute, t.second)
    return jd + fr


def main() -> None:
    baixar_tudo()
    cat = montar_catalogo(EPOCA_REF)
    print(f"Catálogo LEO: {len(cat)} objetos")
    sats = satrecs_do_catalogo(cat)

    t = time.time()
    conj = triagem(sats, jd_ref(), JANELA_H, DELTA_D_MAX, dt=DT, progresso=True)
    print(f"Triagem: {len(conj)} pares < {DELTA_D_MAX} km em {time.time() - t:.0f} s")

    norad = cat["norad"].to_numpy()
    conj.insert(0, "norad_j", norad[conj["j"]])
    conj.insert(0, "norad_i", norad[conj["i"]])
    conj = conj.drop(columns=["i", "j"])

    PROC.mkdir(parents=True, exist_ok=True)
    cat.to_csv(PROC / "nos.csv", index=False)
    conj.to_csv(PROC / "conjuncoes.csv", index=False, float_format="%.5f")
    print("Arquivos gravados em", PROC)


if __name__ == "__main__":
    main()
