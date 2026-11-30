"""Coleta dos dados no CelesTrak (elementos orbitais GP/TLE + catálogo SATCAT) e montagem dos nós.

Os arquivos brutos ficam em ``data/raw`` e funcionam como cache: nada é baixado de novo
se o arquivo já existir.
"""
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests

RAW = Path(__file__).resolve().parents[1] / "data" / "raw"

GP_URL = "https://celestrak.org/NORAD/elements/gp.php"
SATCAT_URL = "https://celestrak.org/pub/satcat.csv"

# Grupos prontos do CelesTrak + buscas por nome (corpos de foguete, detritos e satélites antigos)
GRUPOS = ["active", "fengyun-1c-debris", "iridium-33-debris", "cosmos-2251-debris",
          "cosmos-1408-debris", "analyst", "last-30-days", "visual"]
NOMES = {"RB": "R/B", "DEB": "DEB", "COSMOS": "COSMOS", "METEOR": "METEOR",
         "ORBCOMM": "ORBCOMM", "GLOBALSTAR": "GLOBALSTAR", "IRIDIUM": "IRIDIUM",
         "NOAA": "NOAA", "OPS": "OPS", "OBJECT": "OBJECT", "OSCAR": "OSCAR",
         "GONETS": "GONETS", "DMSP": "DMSP"}

MU = 398600.4418      # km^3/s^2
R_TERRA = 6378.137    # km

STATUS_ATIVO = {"+", "P", "B", "S", "X"}   # códigos de satélite operacional no SATCAT
CONSTELACOES = {"STARLINK": "Starlink", "ONEWEB": "OneWeb", "KUIPER": "Kuiper",
                "QIANFAN": "Qianfan", "HULIANWANG": "Guowang", "IRIDIUM": "Iridium",
                "FLOCK": "Planet", "DOVE": "Planet", "SKYSAT": "Planet", "LEMUR": "Spire",
                "GLOBALSTAR": "Globalstar", "ORBCOMM": "Orbcomm", "YAOGAN": "Yaogan",
                "JILIN": "Jilin", "COSMOS": "Cosmos", "ICEYE": "ICEYE", "HAWK": "HawkEye",
                "GONETS": "Gonets"}


def baixar(url, destino, params=None):
    if destino.exists() and destino.stat().st_size > 0:
        return
    destino.parent.mkdir(parents=True, exist_ok=True)
    r = requests.get(url, params=params, timeout=120)
    r.raise_for_status()
    destino.write_bytes(r.content)
    time.sleep(1.0)   # o CelesTrak pede para não fazer requisições seguidas


def baixar_tudo():
    baixar(SATCAT_URL, RAW / "satcat.csv")
    for g in GRUPOS:
        baixar(GP_URL, RAW / f"gp_{g}.csv", {"GROUP": g, "FORMAT": "csv"})
    for rotulo, nome in NOMES.items():
        baixar(GP_URL, RAW / f"gp_name_{rotulo}.csv", {"NAME": nome, "FORMAT": "csv"})


def carregar_gp():
    """Une todos os arquivos GP, mantendo o elemento orbital mais recente de cada objeto."""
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


def constelacao(nome):
    for prefixo, rotulo in CONSTELACOES.items():
        if nome.upper().startswith(prefixo):
            return rotulo
    return "Outros"


def origem(nome):
    """Objeto-pai de um detrito: 'FENGYUN 1C DEB' -> 'FENGYUN 1C'."""
    n = nome.upper().strip()
    for sufixo in (" DEB", " R/B"):
        if n.find(sufixo) > 0:
            return n[:n.find(sufixo)].strip()
    return n


def montar_catalogo(epoca_ref, idade_max_dias=10.0):
    """Tabela de nós: objetos em LEO (apogeu < 2000 km, perigeu > 150 km) com TLE recente."""
    cat = carregar_gp()
    numericas = ["MEAN_MOTION", "ECCENTRICITY", "INCLINATION", "RA_OF_ASC_NODE",
                 "ARG_OF_PERICENTER", "MEAN_ANOMALY", "BSTAR"]
    cat[numericas] = cat[numericas].astype(float)
    cat["NORAD_CAT_ID"] = cat["NORAD_CAT_ID"].astype(int)

    # semi-eixo maior a partir do movimento médio (revoluções/dia -> rad/s)
    n = cat["MEAN_MOTION"] * 2 * np.pi / 86400.0
    a = (MU / n ** 2) ** (1 / 3)
    cat["altitude_km"] = a - R_TERRA
    cat["perigeu_km"] = a * (1 - cat["ECCENTRICITY"]) - R_TERRA
    cat["apogeu_km"] = a * (1 + cat["ECCENTRICITY"]) - R_TERRA
    idade = (epoca_ref - pd.to_datetime(cat["EPOCH"])).dt.total_seconds() / 86400.0
    cat = cat[(cat["apogeu_km"] < 2000) & (cat["perigeu_km"] > 150) & (idade.abs() <= idade_max_dias)]

    # metadados do SATCAT; ficam de fora objetos já reentrados ou sem registro
    sc = pd.read_csv(RAW / "satcat.csv")[["NORAD_CAT_ID", "OBJECT_TYPE", "OPS_STATUS_CODE",
                                          "OWNER", "DECAY_DATE"]]
    cat = cat.merge(sc, on="NORAD_CAT_ID", how="left")
    cat = cat[cat["DECAY_DATE"].isna() & cat["OBJECT_TYPE"].isin(["PAY", "R/B", "DEB"])].copy()

    tipo = cat["OBJECT_TYPE"]
    ativo = (tipo == "PAY") & cat["OPS_STATUS_CODE"].isin(STATUS_ATIVO)
    cat["status"] = np.where(ativo, "Ativo", "Inativo")
    cat["classe"] = np.select([ativo, tipo == "PAY", tipo == "R/B", tipo == "DEB"],
                              ["Satélite ativo", "Satélite inativo", "Corpo de foguete", "Detrito"],
                              default="Desconhecido")
    cat["pais"] = cat["OWNER"].fillna("TBD")
    cat["constelacao"] = np.where(tipo == "PAY", cat["OBJECT_NAME"].map(constelacao), "—")
    cat["origem"] = np.where(tipo != "PAY", cat["OBJECT_NAME"].map(origem), "—")
    cat["nome"] = cat["OBJECT_NAME"]
    cat["norad"] = cat["NORAD_CAT_ID"]
    cat["inclinacao_deg"] = cat["INCLINATION"]
    cat["raan_deg"] = cat["RA_OF_ASC_NODE"]
    return cat.sort_values("norad").reset_index(drop=True)
