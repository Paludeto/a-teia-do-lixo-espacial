"""Coleta e tratamento dos dados: elementos orbitais (GP/TLE) e catálogo SATCAT do CelesTrak.

Os arquivos brutos ficam em ``data/raw`` e funcionam como cache: nada é baixado de novo
se o arquivo já existir (o CelesTrak pede que os dados não sejam requisitados repetidamente).
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests

RAIZ = Path(__file__).resolve().parents[1]
RAW = RAIZ / "data" / "raw"

GP_URL = "https://celestrak.org/NORAD/elements/gp.php"
SATCAT_URL = "https://celestrak.org/pub/satcat.csv"

# Consultas ao CelesTrak. "GROUP" são grupos prontos; "NAME" é busca por nome, usada para
# recuperar corpos de foguete, detritos e famílias de satélites inativos, que não têm grupo.
GRUPOS = ["active", "fengyun-1c-debris", "iridium-33-debris", "cosmos-2251-debris",
          "cosmos-1408-debris", "analyst", "last-30-days", "visual"]
NOMES = {"RB": "R/B", "DEB": "DEB", "COSMOS": "COSMOS", "METEOR": "METEOR",
         "ORBCOMM": "ORBCOMM", "GLOBALSTAR": "GLOBALSTAR", "IRIDIUM": "IRIDIUM",
         "NOAA": "NOAA", "OPS": "OPS", "OBJECT": "OBJECT", "OSCAR": "OSCAR",
         "GONETS": "GONETS", "DMSP": "DMSP"}

MU = 398600.4418      # km^3/s^2
R_TERRA = 6378.137    # km

STATUS_ATIVO = {"+", "P", "B", "S", "X"}
TIPO = {"PAY": "Payload", "R/B": "Corpo de foguete", "DEB": "Detrito", "UNK": "Desconhecido"}


def _baixar(url: str, destino: Path, params: dict | None = None) -> None:
    if destino.exists() and destino.stat().st_size > 0:
        return
    destino.parent.mkdir(parents=True, exist_ok=True)
    r = requests.get(url, params=params, timeout=120,
                     headers={"User-Agent": "Mozilla/5.0 (research script)"})
    r.raise_for_status()
    destino.write_bytes(r.content)
    time.sleep(1.0)


def baixar_tudo() -> None:
    """Baixa SATCAT e todos os conjuntos de elementos (apenas o que faltar no cache)."""
    _baixar(SATCAT_URL, RAW / "satcat.csv")
    for g in GRUPOS:
        _baixar(GP_URL, RAW / f"gp_{g}.csv", {"GROUP": g, "FORMAT": "csv"})
    for rotulo, nome in NOMES.items():
        _baixar(GP_URL, RAW / f"gp_name_{rotulo}.csv", {"NAME": nome, "FORMAT": "csv"})


def carregar_gp() -> pd.DataFrame:
    """Une todos os arquivos GP, mantendo o elemento mais recente de cada objeto."""
    partes = []
    for f in sorted(RAW.glob("gp_*.csv")):
        try:
            partes.append(pd.read_csv(f, dtype=str))
        except pd.errors.EmptyDataError:
            pass
    gp = pd.concat(partes, ignore_index=True)
    gp = gp[gp["NORAD_CAT_ID"].notna() & gp["MEAN_MOTION"].notna()]
    gp = gp.sort_values("EPOCH").drop_duplicates("NORAD_CAT_ID", keep="last")
    return gp.reset_index(drop=True)


def _constelacao(nome: str) -> str:
    n = nome.upper()
    for chave, rot in [("STARLINK", "Starlink"), ("ONEWEB", "OneWeb"), ("KUIPER", "Kuiper"),
                       ("QIANFAN", "Qianfan"), ("HULIANWANG", "Guowang"), ("IRIDIUM", "Iridium"),
                       ("FLOCK", "Planet"), ("DOVE", "Planet"), ("SKYSAT", "Planet"),
                       ("LEMUR", "Spire"), ("GLOBALSTAR", "Globalstar"), ("ORBCOMM", "Orbcomm"),
                       ("YAOGAN", "Yaogan"), ("JILIN", "Jilin"), ("COSMOS", "Cosmos"),
                       ("ICEYE", "ICEYE"), ("HAWK", "HawkEye"), ("GONETS", "Gonets")]:
        if n.startswith(chave):
            return rot
    return "Outros"


def _origem_detrito(nome: str) -> str:
    """'FENGYUN 1C DEB' -> 'FENGYUN 1C' (objeto-pai do fragmento)."""
    n = nome.upper().strip()
    for suf in (" DEB", " R/B"):
        pos = n.find(suf)
        if pos > 0:
            return n[:pos].strip()
    return n


def _classe_rcs(rcs: float) -> str:
    if np.isnan(rcs):
        return "Desconhecido"
    if rcs > 1.0:
        return "Grande"
    if rcs >= 0.1:
        return "Médio"
    return "Pequeno"


def montar_catalogo(epoca_ref: pd.Timestamp, idade_max_dias: float = 10.0,
                    apogeu_max_km: float = 2000.0) -> pd.DataFrame:
    """Tabela de nós: elementos orbitais + metadados do SATCAT, restrita à órbita baixa.

    Filtros: apogeu < ``apogeu_max_km`` (LEO) e elemento orbital com no máximo
    ``idade_max_dias`` de idade em relação a ``epoca_ref`` (TLEs velhos propagam mal).
    """
    gp = carregar_gp()
    num = ["MEAN_MOTION", "ECCENTRICITY", "INCLINATION", "RA_OF_ASC_NODE",
           "ARG_OF_PERICENTER", "MEAN_ANOMALY", "BSTAR"]
    gpn = gp.copy()
    gpn[num] = gpn[num].astype(float)
    gpn["NORAD_CAT_ID"] = gpn["NORAD_CAT_ID"].astype(int)
    gpn["epoca"] = pd.to_datetime(gpn["EPOCH"])

    n = gpn["MEAN_MOTION"] * 2 * np.pi / 86400.0          # rad/s
    a = (MU / n ** 2) ** (1 / 3)
    gpn["semi_eixo_km"] = a
    gpn["perigeu_km"] = a * (1 - gpn["ECCENTRICITY"]) - R_TERRA
    gpn["apogeu_km"] = a * (1 + gpn["ECCENTRICITY"]) - R_TERRA
    gpn["altitude_km"] = a - R_TERRA
    gpn["periodo_min"] = 1440.0 / gpn["MEAN_MOTION"]
    gpn["idade_dias"] = (epoca_ref - gpn["epoca"]).dt.total_seconds() / 86400.0

    ok = (gpn["apogeu_km"] < apogeu_max_km) & (gpn["perigeu_km"] > 150) \
        & (gpn["idade_dias"].abs() <= idade_max_dias)
    gpn = gpn[ok]

    sc = pd.read_csv(RAW / "satcat.csv")
    sc = sc[["NORAD_CAT_ID", "OBJECT_TYPE", "OPS_STATUS_CODE", "OWNER", "LAUNCH_DATE",
             "DECAY_DATE", "RCS"]]
    cat = gpn.merge(sc, on="NORAD_CAT_ID", how="left")
    # fora: objetos já reentrados e objetos sem registro no SATCAT (sem metadados)
    cat = cat[cat["DECAY_DATE"].isna() & cat["OBJECT_TYPE"].isin(["PAY", "R/B", "DEB"])]

    cat["tipo"] = cat["OBJECT_TYPE"].map(TIPO).fillna("Desconhecido")
    ativo = cat["OPS_STATUS_CODE"].isin(STATUS_ATIVO) & (cat["OBJECT_TYPE"] == "PAY")
    cat["status"] = np.where(ativo, "Ativo", "Inativo")
    cat["classe"] = np.select(
        [ativo, cat["OBJECT_TYPE"] == "PAY", cat["OBJECT_TYPE"] == "R/B", cat["OBJECT_TYPE"] == "DEB"],
        ["Satélite ativo", "Satélite inativo", "Corpo de foguete", "Detrito"], "Desconhecido")
    cat["pais"] = cat["OWNER"].fillna("TBD")
    cat["rcs_m2"] = cat["RCS"].astype(float)
    cat["tamanho"] = cat["rcs_m2"].map(_classe_rcs)
    cat["ano_lancamento"] = pd.to_datetime(cat["LAUNCH_DATE"], errors="coerce").dt.year
    cat["constelacao"] = np.where(cat["OBJECT_TYPE"] == "PAY",
                                  cat["OBJECT_NAME"].map(_constelacao), "—")
    cat["origem"] = np.where(cat["OBJECT_TYPE"].isin(["DEB", "R/B"]),
                             cat["OBJECT_NAME"].map(_origem_detrito), "—")
    cat = cat.rename(columns={"OBJECT_NAME": "nome", "NORAD_CAT_ID": "norad",
                              "INCLINATION": "inclinacao_deg", "ECCENTRICITY": "excentricidade",
                              "RA_OF_ASC_NODE": "raan_deg"})
    return cat.sort_values("norad").reset_index(drop=True)
