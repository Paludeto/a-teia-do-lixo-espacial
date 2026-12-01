<div align="center">

# A Teia do Lixo Espacial

**Orbital Proximity Network and Kessler Cascade Risk in Low Earth Orbit**

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![License: GPL v3](https://img.shields.io/badge/License-GPLv3-blue.svg)](LICENSE)
[![Data: CelesTrak](https://img.shields.io/badge/Data-CelesTrak-1F4E79)](https://celestrak.org/)
[![NetworkX](https://img.shields.io/badge/Graphs-NetworkX-orange)](https://networkx.org/)
[![Propagation: SGP4](https://img.shields.io/badge/Propagation-SGP4-6A1B9A)](https://pypi.org/project/sgp4/)

**English** · [Português (Brasil)](README.pt-BR.md)

</div>

---

<p align="center">
  <img src="docs/images/rede-paciente-zero.png" alt="Two-hop neighbourhood of COSMOS 1862, the most central passive object in the conjunction network" width="70%" />
</p>

## Overview

Low Earth Orbit (LEO) is crowded with active satellites, dead satellites, spent rocket stages and fragments from past explosions and collisions, all moving at more than 27,000 km/h. In 1978, Donald Kessler showed that above a critical density each collision produces enough fragments to cause new collisions — a chain reaction known as the **Kessler Syndrome**.

This repository treats the problem as a **network**. Every catalogued object in LEO is a node, and two objects are linked when they pass within **5 km** of each other during a 24-hour window. The project was developed for the **Network Science** course (*Ciência das Redes*) at **UTFPR – Curitiba**, taught by Prof. Ricardo Lüders.

The study answers four questions:

- **Patient zero** — which objects are risk hubs, and whose destruction would reach the most satellites?
- **Orbital communities** — is risk homogeneous, or concentrated in specific altitude and inclination bands?
- **Kessler cascade** — what happens when a hub breaks up into *k* fragments, and is there a critical point?
- **Assortativity** — does risk concentrate by object type, country or constellation?

---

## Key Findings

| Metric | Value |
| :--- | :--- |
| Nodes (catalogued LEO objects) | **27,216** |
| Edges (pairs closer than 5 km in 24 h) | **50,676** |
| Mean degree / giant component | **3.72** / **74%** of nodes |
| Share of conjunctions in the 450–500 km shell | **69%** (with 37% of the objects) |
| Most central passive object ("patient zero") | **COSMOS 1862**, dead Soviet satellite at 466 km, 39 neighbours |
| Louvain modularity (configuration null model) | **0.69** (0.48) |
| Nodes removed by degree to dismantle the network | **27%** |
| Spearman ρ, degree vs. fragment-cloud reach | **0.72** |
| Critical impact radius for a cascade (k = 100, 1 day) | **≈ 140 m** |
| Assortativity by altitude band / status / country | **0.75** / **0.68** / **0.24** |

- **Risk is structural, not concentrated in a few hubs.** The network is not scale-free: hubs are simply everyone living in the crowded megaconstellation shell, and a quarter of all objects must be removed to break it apart.
- **Communities are altitude shells.** Thin, dense megaconstellation layers around 465–485 km and thick debris clouds between 770 and 860 km; debris objects act as bridges between them.
- **Network position predicts damage.** Objects with higher degree generate fragment clouds that reach more objects. Breaking COSMOS 1862 into 200 fragments takes its reach from 39 to 1,579 objects in one day.
- **The chain reaction has a threshold.** Below a critical impact radius the cascade dies out; above it, it grows exponentially. With realistic collision radii, each generation takes months to years.

<p align="center">
  <img src="docs/images/robustez.png" alt="Giant component fraction versus fraction of nodes removed, for random failure and targeted attacks" width="48%" />
  <img src="docs/images/cascata-kessler.png" alt="Critical boundary and simulated cascade growth for four impact radii" width="48%" />
</p>

---

## Methodology

```mermaid
flowchart LR
    A["CelesTrak<br/>GP/TLE + SATCAT"] --> B["LEO catalogue<br/>(27,216 objects)"]
    B --> C["SGP4 propagation<br/>24 h, 20 s steps"]
    C --> D["k-d tree screening<br/>+ closed-form d_min"]
    D --> E["Graph G = (V, E)<br/>edge if d_min < 5 km<br/>w = 1 / d_min"]
    E --> F["Centralities<br/>Louvain<br/>Percolation<br/>Assortativity"]
    E --> G["Fragmentation &<br/>cascade simulation"]
```

1. **Data.** Orbital elements (GP/TLE) and the SATCAT catalogue were downloaded from CelesTrak on 2026-11-14. Objects with apogee above 2,000 km, elements older than 10 days, or no SATCAT record were removed. Nodes are enriched with object class, operational status, owner, constellation, debris origin and radar cross-section.
2. **Edges.** All objects are propagated with SGP4 from 2026-11-14 12:00 UTC for 24 h. At every step a k-d tree finds candidate pairs, and the minimum distance is computed in closed form assuming linear relative motion between samples. Pairs with relative speed below 0.1 km/s (docked or formation-flying objects) are discarded.
3. **Network analysis.** Degree, PageRank, betweenness, Louvain communities, node-removal percolation (random and targeted) and Newman assortativity, each compared against a null model.
4. **Simulation.** Fragmentation applies an isotropic, log-normal velocity kick (median 80 m/s) to each fragment and propagates the cloud against the whole catalogue. The cascade is modelled as a branching process in daily generations, with an artificial impact radius as the control parameter.

> **Limitations.** TLEs are accurate to roughly 1 km and the window covers a single day, so edges measure shared space rather than calibrated collision probability. Active satellites manoeuvre, which is not in the data. Only catalogued objects (≳ 10 cm) are included, and the fragmentation model ignores mass, area and drag.

---

## Project Structure

```text
a-teia-do-lixo-espacial/
├── data/
│   ├── raw/                    # Frozen CelesTrak snapshot (TLE + SATCAT), 2026-11-14
│   └── processed/              # Nodes, conjunctions, simulation caches and GEXF network
├── docs/
│   ├── images/                 # Showcase figures for this README
│   ├── relatorio.pdf           # Written report (Portuguese)
│   └── slides/
│       ├── apresentacao-final.pdf / .pptx   # Final presentation (Portuguese)
│       ├── notas-do-apresentador.md         # Speaker notes
│       └── deck/                            # Editable slide sources
├── figures/                    # Figures generated by the notebook
├── src/
│   ├── coleta.py               # CelesTrak download, LEO filter and node enrichment
│   ├── conjuncoes.py           # Vectorised SGP4 propagation and conjunction screening
│   ├── construir_rede.py       # Pipeline that writes nos.csv and conjuncoes.csv
│   ├── cascata.py              # Fragmentation model and cascade simulation
│   ├── relatorio_celulas.py    # Notebook source (text + analysis)
│   └── gerar_notebook.py       # Builds relatorio.ipynb from the file above
├── relatorio.ipynb             # Executed report notebook (Portuguese)
├── requirements.txt
├── README.md                   # English documentation (default)
├── README.pt-BR.md             # Portuguese documentation
└── LICENSE                     # GNU General Public License v3.0
```

---

## Getting Started

### Prerequisites

- **Python 3.10+**

### Installation

```bash
git clone https://github.com/Paludeto/a-teia-do-lixo-espacial.git
cd a-teia-do-lixo-espacial

python -m venv .venv
# Windows (PowerShell):
.venv\Scripts\Activate.ps1
# Linux / macOS:
source .venv/bin/activate

pip install -r requirements.txt
```

### Usage

```bash
# 1. Build the network: catalogue + SGP4 propagation + conjunction screening (~2 min)
python src/construir_rede.py

# 2. Rebuild and execute the report notebook (centralities, communities, simulations)
python src/gerar_notebook.py
jupyter nbconvert --to notebook --execute relatorio.ipynb --output relatorio.ipynb --ExecutePreprocessor.timeout=3600
```

The CelesTrak snapshot in `data/raw/` is **not downloaded again** if it already exists, which keeps results reproducible (TLEs change several times a day). To rerun the study with current data, delete `data/raw/` and `data/processed/` and update `EPOCA_REF` in `src/construir_rede.py`. Fragmentation and cascade results are also cached in `data/processed/`; delete `frag_*.csv` and `cascata_*.csv` to simulate again.

The full network, with every attribute and metric, is exported to `data/processed/rede_lixo_espacial.gexf` and can be opened directly in [Gephi](https://gephi.org/).

---

## Authors

- **Gabriel Paludeto** — [paludeto@alunos.utfpr.edu.br](mailto:paludeto@alunos.utfpr.edu.br)
- **Julia Romanetto dos Santos** — [juliaromanetto@alunos.utfpr.edu.br](mailto:juliaromanetto@alunos.utfpr.edu.br)

**Use of AI:** Claude (Anthropic) was used as an aid in writing the code and designing the methodology.

## References

- Kessler, D. J., & Cour-Palais, B. G. (1978). *Collision frequency of artificial satellites: The creation of a debris belt*. Journal of Geophysical Research, 83(A6), 2637–2646.
- Vallado, D. A., Crawford, P., Hujsak, R., & Kelso, T. S. (2006). *Revisiting Spacetrack Report #3*. AIAA/AAS Astrodynamics Specialist Conference, AIAA 2006-6753.
- Johnson, N. L., Krisko, P. H., Liou, J.-C., & Anz-Meador, P. D. (2001). *NASA's new breakup model of EVOLVE 4.0*. Advances in Space Research, 28(9), 1377–1384.
- Blondel, V. D., Guillaume, J.-L., Lambiotte, R., & Lefebvre, E. (2008). *Fast unfolding of communities in large networks*. Journal of Statistical Mechanics, P10008.
- Newman, M. E. J. (2003). *Mixing patterns in networks*. Physical Review E, 67, 026126.
- Molloy, M., & Reed, B. (1995). *A critical point for random graphs with a given degree sequence*. Random Structures & Algorithms, 6(2–3), 161–180.
- Barabási, A.-L. (2016). *Network Science*. Cambridge University Press.
- Kelso, T. S. *CelesTrak*. [celestrak.org](https://celestrak.org/)

## License

This project is licensed under the **GNU General Public License v3.0** — see the [LICENSE](LICENSE) file for details.
