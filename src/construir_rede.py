"""Constrói a rede: coleta -> catálogo LEO -> triagem de conjunções -> CSVs em data/processed.

Uso:  python src/construir_rede.py

Gera ``nos.csv`` (um objeto por linha) e ``conjuncoes.csv`` (pares com d_min < 10 km).
O relatório usa d_min < 5 km; guardar até 10 km permite variar o limiar sem refazer a propagação.
"""
from pathlib import Path

import pandas as pd
from sgp4.api import jday

from coleta import baixar_tudo, montar_catalogo
from conjuncoes import satrecs_do_catalogo, triagem

PROC = Path(__file__).resolve().parents[1] / "data" / "processed"

EPOCA_REF = pd.Timestamp("2026-11-14 12:00:00")   # início da janela (UTC)
JANELA_H = 24.0                                   # duração da janela (h)
DELTA_D_MAX = 10.0                                # maior limiar guardado (km)


def jd_ref():
    t = EPOCA_REF
    jd, fr = jday(t.year, t.month, t.day, t.hour, t.minute, t.second)
    return jd + fr


def main():
    baixar_tudo()
    cat = montar_catalogo(EPOCA_REF)
    print(f"Catálogo LEO: {len(cat)} objetos")

    conj = triagem(satrecs_do_catalogo(cat), jd_ref(), JANELA_H, DELTA_D_MAX, progresso=True)
    print(f"Triagem: {len(conj)} pares a menos de {DELTA_D_MAX} km")

    # troca os índices internos pelo número NORAD de cada objeto
    norad = cat["norad"].to_numpy()
    conj.insert(0, "norad_j", norad[conj.pop("j")])
    conj.insert(0, "norad_i", norad[conj.pop("i")])

    PROC.mkdir(parents=True, exist_ok=True)
    cat.to_csv(PROC / "nos.csv", index=False)
    conj.to_csv(PROC / "conjuncoes.csv", index=False, float_format="%.5f")


if __name__ == "__main__":
    main()
