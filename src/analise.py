"""Análises da rede de lixo espacial: propriedades, centralidades, comunidades,
percolação, fragmentação, cascata de Kessler e assortatividade.

Uso:  python src/analise.py      (depois de python src/construir_rede.py)

Lê data/processed/nos.csv e conjuncoes.csv, imprime as tabelas no terminal, salva as
figuras em figures/ e grava em data/processed os resultados das simulações (em cache),
as métricas por nó (nos_metricas.csv) e a rede completa para o Gephi (rede_lixo_espacial.gexf).
Os resultados estão discutidos em docs/relatorio.pdf.
"""
import sys, warnings
from pathlib import Path
RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "src"))
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import networkx as nx
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import sparse, stats
from scipy.sparse.csgraph import connected_components

from construir_rede import EPOCA_REF, JANELA_H, jd_ref
from conjuncoes import satrecs_do_catalogo
from cascata import fragmentar, conjuncoes_dos_fragmentos, cascata

PROC, FIG = RAIZ / "data" / "processed", RAIZ / "figures"
FIG.mkdir(exist_ok=True)


def mostrar(obj):
    """Imprime uma tabela no terminal (no notebook, era display())."""
    if hasattr(obj, "data") and hasattr(obj, "format"):   # pandas Styler
        obj = obj.data
    print(obj.to_string() if hasattr(obj, "to_string") else obj)
    print()

DELTA_D = 5.0     # km   - aresta se d_min < DELTA_D
V_MIN   = 0.1     # km/s - abaixo disso o par voa em formação (não é conjunção)
D_PISO  = 0.1     # km   - piso de d_min no peso
SEMENTE = 42

CORES = {"Satélite ativo": "#2a78d6", "Satélite inativo": "#7a7a85",
         "Corpo de foguete": "#e4572e", "Detrito": "#e0a100"}
CLASSES = list(CORES)
plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.alpha": 0.25, "font.size": 10,
                     "axes.titlesize": 11, "axes.titleweight": "bold"})
pd.options.display.float_format = "{:,.3f}".format

nos = pd.read_csv(PROC / "nos.csv", dtype={"OBJECT_ID": str})
conj = pd.read_csv(PROC / "conjuncoes.csv")
validos = conj[conj.v_rel >= V_MIN]                 # descarta pares co-orbitais
arestas = validos[validos.d_min < DELTA_D].copy()
arestas["w"] = 1.0 / arestas.d_min.clip(lower=D_PISO)

G = nx.Graph()
for linha in nos[["norad", "nome", "classe", "pais", "altitude_km"]].to_dict("records"):
    G.add_node(linha.pop("norad"), **linha)
for u, v, w, d, vr in zip(arestas.norad_i, arestas.norad_j, arestas.w, arestas.d_min, arestas.v_rel):
    G.add_edge(u, v, weight=w, d_min=d, v_rel=vr)

nos = nos.set_index("norad", drop=False)
N, L = G.number_of_nodes(), G.number_of_edges()
print(f"Janela: {EPOCA_REF} UTC + {JANELA_H:.0f} h | Δd = {DELTA_D} km")
print(f"Nós: {N:,} | Arestas: {L:,} | pares co-orbitais descartados: "
      f"{((conj.d_min < DELTA_D) & (conj.v_rel < V_MIN)).sum()}")

comp = nos.groupby("classe").agg(objetos=("norad", "size"), alt_mediana_km=("altitude_km", "median")).loc[CLASSES]
comp["%"] = 100 * comp.objetos / N
mostrar(comp.style.format({"alt_mediana_km": "{:.0f}", "%": "{:.1f}"}))

fig, ax = plt.subplots(1, 2, figsize=(13, 4.2))
ax[0].hist([nos.altitude_km[nos.classe == c] for c in CLASSES], bins=np.arange(150, 2001, 25),
           stacked=True, color=list(CORES.values()), label=CLASSES)
ax[0].set(xlabel="Altitude média (km)", ylabel="Objetos por faixa de 25 km", yscale="log",
          title="Distribuição dos objetos em altitude")
ax[0].legend(frameon=False)
for c in CLASSES[::-1]:
    m = nos.classe == c
    ax[1].scatter(nos.inclinacao_deg[m], nos.altitude_km[m], s=2, alpha=0.35, color=CORES[c],
                  label=c, rasterized=True)
ax[1].set(xlabel="Inclinação (graus)", ylabel="Altitude média (km)", ylim=(150, 1700),
          title="Mapa orbital dos nós")
ax[1].legend(frameon=False, markerscale=5, loc="upper left")
fig.tight_layout(); fig.savefig(FIG / "01_populacao.png", dpi=160); plt.close(fig)

def fracao_gigante_er(k):
    """Fração na componente gigante de um grafo de Erdős–Rényi com grau médio k (S = 1 - e^{-kS})."""
    s = 0.5
    for _ in range(300):
        s = 1 - np.exp(-k * s)
    return s if k > 1 else 0.0

graus = pd.Series(dict(G.degree()))
k_med = 2 * L / N
comps = sorted(nx.connected_components(G), key=len, reverse=True)
GC = G.subgraph(comps[0])

# distâncias a partir de 300 nós sorteados na componente gigante
rng = np.random.default_rng(SEMENTE)
fontes = rng.choice(list(GC.nodes), 300, replace=False)
dist = np.concatenate([list(nx.single_source_shortest_path_length(GC, s).values()) for s in fontes])
dist = dist[dist > 0]

props = pd.Series({
    "Nós (N)": N, "Arestas (L)": L, "Grau médio ⟨k⟩": k_med, "Grau máximo": graus.max(),
    "Variância/média do grau (Poisson = 1)": graus.var() / k_med,
    "Nós isolados (%)": 100 * (graus == 0).mean(),
    "Componente gigante (% dos nós)": 100 * len(comps[0]) / N,
    "  ... prevista por Erdős–Rényi (%)": 100 * fracao_gigante_er(k_med),
    "Distância média na comp. gigante": dist.mean(),
    "  ... ln N / ln ⟨k⟩ (aleatória)": np.log(N) / np.log(k_med),
    "Diâmetro aproximado": dist.max(),
    "Clustering médio": nx.average_clustering(G),
})
mostrar(props.to_frame("valor").style.format("{:,.3f}"))

fig, ax = plt.subplots(figsize=(6.5, 4.2))
ks = np.arange(1, graus.max() + 1)
ax.loglog(ks, [(graus >= k).mean() for k in ks], "o", ms=4, color="#222", label="Rede orbital")
ax.loglog(ks, stats.poisson.sf(ks - 1, k_med), "--", color="#999", label=f"Poisson (⟨k⟩ = {k_med:.2f})")
ax.set(xlabel="Grau k", ylabel="P(K ≥ k)", ylim=(2e-5, 1.5), title="Distribuição de grau (CCDF)")
ax.legend(frameon=False)
fig.tight_layout(); fig.savefig(FIG / "02_propriedades.png", dpi=160); plt.close(fig)
print(f"Velocidade relativa mediana: {arestas.v_rel.median():.1f} km/s "
      f"| arestas acima de 10 km/s: {100 * (arestas.v_rel > 10).mean():.0f}%")

idx = pd.Series(np.arange(N), index=nos.index)          # norad -> posição 0..N-1
vi, vj = idx[validos.norad_i].to_numpy(), idx[validos.norad_j].to_numpy()

def maior_componente(i, j, n=N):
    """Fração dos n nós na maior componente do grafo com arestas (i, j)."""
    A = sparse.coo_matrix((np.ones(len(i)), (i, j)), shape=(n, n))
    _, rotulos = connected_components(A, directed=False)
    return np.bincount(rotulos).max() / n

sens = []
for d in np.arange(0.25, 10.01, 0.25):
    m = validos.d_min.to_numpy() < d
    k = 2 * m.sum() / N
    sens.append((d, k, maior_componente(vi[m], vj[m]), fracao_gigante_er(k)))
sens = pd.DataFrame(sens, columns=["delta_d", "k_medio", "S", "S_ER"])
d_critico = np.interp(1.0, sens.k_medio, sens.delta_d)
print(f"⟨k⟩ = 1 em Δd ≈ {d_critico:.1f} km")
mostrar(sens[sens.delta_d.isin([1, 2, 3, 5, 10])].set_index("delta_d"))

cent = pd.DataFrame({
    "grau": graus,
    "pagerank": pd.Series(nx.pagerank(G, weight="weight")),
    "intermediacao": pd.Series(nx.betweenness_centrality(G, k=400, seed=SEMENTE)),  # 400 pivôs
    "ativos_vizinhos": pd.Series({n: sum(G.nodes[v]["classe"] == "Satélite ativo" for v in G[n]) for n in G}),
})
tab = nos.join(cent)
cols = ["nome", "classe", "pais", "altitude_km", "inclinacao_deg", "grau", "ativos_vizinhos", "pagerank"]
fmt = {"altitude_km": "{:.0f}", "inclinacao_deg": "{:.1f}", "pagerank": "{:.2e}"}

print("Top 10 por PageRank ponderado (toda a rede):")
mostrar(tab.sort_values("pagerank", ascending=False)[cols].head(10).style.format(fmt))

# paciente zero: objeto SEM capacidade de manobra com mais satélites ativos vizinhos
passivos = tab[tab.classe != "Satélite ativo"]
top_pz = passivos.sort_values(["ativos_vizinhos", "pagerank"], ascending=False)[cols].head(10)
print("Candidatos a paciente zero (objetos passivos):")
mostrar(top_pz.style.format(fmt))
PZ = top_pz.index[0]
print(f"Paciente zero escolhido: {nos.nome[PZ]} (NORAD {PZ})")

fig, ax = plt.subplots(1, 2, figsize=(12, 4.2))
top1 = int(0.01 * N)
comp_top = pd.DataFrame({
    "População": tab.classe.value_counts(normalize=True),
    "Top 1%\nPageRank": tab.nlargest(top1, "pagerank").classe.value_counts(normalize=True),
    "Top 1%\nintermediação": tab.nlargest(top1, "intermediacao").classe.value_counts(normalize=True),
}).fillna(0).loc[CLASSES]
base = np.zeros(3)
for c in CLASSES:
    ax[0].bar(comp_top.columns, 100 * comp_top.loc[c], bottom=base, color=CORES[c], label=c)
    base += 100 * comp_top.loc[c].to_numpy()
ax[0].set(ylabel="% dos objetos", title="Quem são os hubs?", ylim=(0, 125), yticks=range(0, 101, 20)); ax[0].grid(False)
ax[0].legend(frameon=False, fontsize=8, ncol=2, loc="upper center")

faixas = np.arange(250, 1601, 25)
porf = tab.groupby(pd.cut(tab.altitude_km, faixas, labels=faixas[:-1]), observed=False).grau.agg(["size", "mean"])
ax[1].bar(faixas[:-1], porf["size"], width=25, align="edge", color="#cfd6e4")
ax[1].set(xlabel="Altitude média (km)", ylabel="Objetos por faixa de 25 km", yscale="log",
          title="Onde o risco se concentra")
ax2 = ax[1].twinx(); ax2.grid(False); ax2.spines["right"].set_visible(True)
ax2.plot(faixas[:-1] + 12.5, porf["mean"], color="#e4572e", lw=1.8)
ax2.set_ylabel("Grau médio na faixa", color="#e4572e")
fig.tight_layout(); fig.savefig(FIG / "04_centralidades.png", dpi=160); plt.close(fig)

faixa = tab.index[(tab.altitude_km >= 450) & (tab.altitude_km < 500)]
dentro = arestas.norad_i.isin(faixa) & arestas.norad_j.isin(faixa)
print(f"Faixa 450–500 km: {100 * len(faixa) / N:.0f}% dos nós, grau médio {tab.grau[faixa].mean():.1f}, "
      f"{100 * dentro.mean():.0f}% das arestas")

# Vizinhança do paciente zero: vizinhos diretos + os 6 vizinhos mais próximos de cada um
viz1 = list(G[PZ])
viz2 = {v for u in viz1 for v in sorted(G[u], key=lambda v: -G[u][v]["weight"])[:6]}
H = G.subgraph({PZ, *viz1, *viz2})
pos = nx.spring_layout(H, seed=SEMENTE, k=0.25, iterations=150, weight=None)

fig, ax = plt.subplots(figsize=(9.5, 7.5))
nx.draw_networkx_edges(H, pos, ax=ax, edge_color="#9aa3b5", alpha=0.6,
                       width=[0.4 + 0.9 * min(H[u][v]["weight"], 2) for u, v in H.edges])
for c in CLASSES:
    nn = [n for n in H if H.nodes[n]["classe"] == c and n != PZ]
    nx.draw_networkx_nodes(H, pos, nodelist=nn, node_size=[18 + 6 * H.degree(n) for n in nn],
                           node_color=CORES[c], label=c, ax=ax, linewidths=0.3, edgecolors="w")
nx.draw_networkx_nodes(H, pos, nodelist=[PZ], node_size=420, node_shape="*", node_color="k", ax=ax)
ax.annotate(nos.nome[PZ], pos[PZ], xytext=(10, 10), textcoords="offset points", weight="bold")
ax.legend(frameon=False, loc="lower left"); ax.axis("off")
ax.set_title(f"Vizinhança de {nos.nome[PZ]}: {H.number_of_nodes()} nós (aresta mais grossa = mais perto)")
fig.tight_layout(); fig.savefig(FIG / "10_ego_paciente_zero.png", dpi=160); plt.close(fig)

comunidades = sorted(nx.community.louvain_communities(G, weight="weight", seed=SEMENTE), key=len, reverse=True)
Q = nx.community.modularity(G, comunidades, weight="weight")
tab["comunidade"] = pd.Series({n: i for i, c in enumerate(comunidades) for n in c})

# modelo nulo: mesma sequência de graus, ligações embaralhadas (modelo de configuração)
Gn = nx.Graph(nx.configuration_model(graus.loc[list(G.nodes)].tolist(), seed=SEMENTE))
Gn.remove_edges_from(nx.selfloop_edges(Gn))
Qn = nx.community.modularity(Gn, nx.community.louvain_communities(Gn, seed=SEMENTE))

grandes = [c for c in comunidades if len(c) >= 30]
print(f"Louvain: {len(grandes)} comunidades com ≥ 30 nós (cobrem {100 * sum(map(len, grandes)) / N:.0f}% dos nós)")
print(f"Modularidade Q = {Q:.3f} | modelo nulo de configuração: {Qn:.3f}")

def eta2(valores, grupos):
    """Fração da variância de `valores` explicada pelos `grupos` (variância entre / variância total)."""
    df = pd.DataFrame({"v": valores, "g": grupos})
    media_grupo = df.groupby("g").v.transform("mean")
    return ((media_grupo - df.v.mean()) ** 2).sum() / ((df.v - df.v.mean()) ** 2).sum()

gc = tab[tab.index.isin(comps[0])]
print("Variância explicada pela comunidade (η²): "
      f"altitude = {eta2(gc.altitude_km, gc.comunidade):.2f}, "
      f"inclinação = {eta2(gc.inclinacao_deg, gc.comunidade):.2f}, "
      f"RAAN = {eta2(np.cos(np.deg2rad(gc.raan_deg)), gc.comunidade):.2f}")

linhas = []
for i, c in enumerate(comunidades[:12]):
    t = tab.loc[list(c)]
    dominante = t.classe.mode().iloc[0]
    linhas.append({"comunidade": i, "nós": len(c),
                   "altitude mediana (km)": t.altitude_km.median(),
                   "IQR altitude (km)": t.altitude_km.quantile(.75) - t.altitude_km.quantile(.25),
                   "inclinação modal (°)": t.inclinacao_deg.round().mode().iloc[0],
                   "classe dominante": f"{dominante} ({100 * (t.classe == dominante).mean():.0f}%)",
                   "grau médio": t.grau.mean()})
mostrar(pd.DataFrame(linhas).set_index("comunidade").style.format(
    {"altitude mediana (km)": "{:.0f}", "IQR altitude (km)": "{:.0f}", "inclinação modal (°)": "{:.0f}",
     "grau médio": "{:.1f}"}))

fig, ax = plt.subplots(figsize=(8, 4.8))
paleta = plt.cm.tab20(np.linspace(0, 1, 20))
outros = ~tab.comunidade.isin(range(12))
ax.scatter(tab.inclinacao_deg[outros], tab.altitude_km[outros], s=1.5, color="#d0d0d0", rasterized=True)
for i in range(12):
    m = tab.comunidade == i
    ax.scatter(tab.inclinacao_deg[m], tab.altitude_km[m], s=3, color=paleta[i], label=f"C{i} ({m.sum()})", rasterized=True)
ax.set(xlabel="Inclinação (graus)", ylabel="Altitude média (km)", ylim=(300, 1600),
       title="As 12 maiores comunidades no plano inclinação × altitude")
ax.legend(frameon=False, markerscale=4, ncol=2, fontsize=8, loc="upper left")
fig.tight_layout(); fig.savefig(FIG / "05_comunidades.png", dpi=160); plt.close(fig)

ei, ej = idx[arestas.norad_i].to_numpy(), idx[arestas.norad_j].to_numpy()
fracoes = np.linspace(0, 0.5, 51)

def curva_remocao(ordem):
    """S após remover, para cada f em `fracoes`, os primeiros f·N nós de `ordem` (lista de norads)."""
    posicao = np.empty(N, dtype=int)
    posicao[idx[ordem].to_numpy()] = np.arange(N)       # em que passo cada nó é removido
    S = []
    for f in fracoes:
        vivo = posicao >= int(f * N)
        m = vivo[ei] & vivo[ej]
        S.append(maior_componente(ei[m], ej[m]))
    return np.array(S)

curvas = {
    "Aleatória (média de 10)": np.mean([curva_remocao(rng.permutation(nos.index)) for _ in range(10)], axis=0),
    "Maior grau": curva_remocao(cent.grau.sort_values(ascending=False).index),
    "Maior PageRank": curva_remocao(cent.pagerank.sort_values(ascending=False).index),
}
# cenário realista ("remoção ativa de detritos"): só objetos passivos podem ser removidos
ordem_passivos = passivos.grau.sort_values(ascending=False).index.append(tab.index[tab.classe == "Satélite ativo"])
curvas["Maior grau, só objetos passivos"] = np.where(fracoes <= len(passivos) / N, curva_remocao(ordem_passivos), np.nan)

fig, ax = plt.subplots(figsize=(7.5, 4.5))
for (nome, S), estilo in zip(curvas.items(), ["--", "-", "-", ":"]):
    ax.plot(100 * fracoes, S, estilo, lw=1.8, label=nome)
ax.set(xlabel="Nós removidos (% de N)", ylabel="Fração dos nós na componente gigante (S)",
       title="Robustez da rede de conjunções")
ax.legend(frameon=False)
fig.tight_layout(); fig.savefig(FIG / "06_robustez.png", dpi=160); plt.close(fig)

def f_critico(S):
    """Menor % de nós removidos que deixa a componente gigante com menos de 1% da rede."""
    abaixo = np.flatnonzero(np.nan_to_num(S, nan=1.0) < 0.01)
    return 100 * fracoes[abaixo[0]] if len(abaixo) else np.nan

mostrar(pd.DataFrame({"S após remover 10%": {k: S[10] for k, S in curvas.items()},
                      "S mínimo": {k: np.nanmin(S) for k, S in curvas.items()},
                      "f crítico (S < 1%) em % de N": {k: f_critico(S) for k, S in curvas.items()}}))
kappa = (graus ** 2).mean() / k_med
print(f"Critério de Molloy–Reed: f_c aleatório teórico = {100 * (1 - 1 / (kappa - 1)):.0f}%")

sats = satrecs_do_catalogo(nos)               # mesma ordem de `idx`
JD0 = jd_ref()
norad_de = nos.index.to_numpy()               # posição -> norad

def com_cache(arquivo, simular):
    """As simulações são lentas: roda uma vez e guarda o resultado em data/processed."""
    if (PROC / arquivo).exists():
        return pd.read_csv(PROC / arquivo)
    df = simular()
    df.to_csv(PROC / arquivo, index=False)
    return df

# --- Experimento A: 40 objetos passivos de graus variados, 50 fragmentos cada ---
K_A = 50
rngA = np.random.default_rng(SEMENTE)
estratos = pd.qcut(passivos.grau.rank(method="first"), 8, labels=False)
pais_A = np.concatenate([rngA.choice(passivos.index[estratos == q], 5, replace=False) for q in range(8)])
pais_A[-5:] = passivos.sort_values("grau", ascending=False).index[:5]   # inclui os 5 maiores hubs passivos

def exp_A():
    r = np.random.default_rng(SEMENTE)
    frags, dono = [], []
    for p in pais_A:
        f = fragmentar(sats[idx[p]], JD0, K_A, r)
        frags += f
        dono += [p] * len(f)
    c = conjuncoes_dos_fragmentos(sats, frags, JD0, JANELA_H, DELTA_D)
    c["pai"] = np.array(dono)[c.frag]
    c["alvo"] = norad_de[c.alvo]
    return c[c.alvo != c.pai]

cA = com_cache("frag_expA.csv", exp_A)
cA = cA[cA.v_rel >= V_MIN]
alcance_A = cA.groupby("pai").alvo.nunique().reindex(pais_A, fill_value=0)
rho, pval = stats.spearmanr(graus[pais_A], alcance_A)

# --- Experimento B: o paciente zero em detalhe, até 200 fragmentos ---
K_B = 200
def exp_B():
    frags = fragmentar(sats[idx[PZ]], JD0, K_B, np.random.default_rng(SEMENTE + 1))
    c = conjuncoes_dos_fragmentos(sats, frags, JD0, JANELA_H, DELTA_D)
    c["alvo"] = norad_de[c.alvo]
    return c[c.alvo != PZ]

cB = com_cache("frag_expB.csv", exp_B)
cB = cB[cB.v_rel >= V_MIN]
cB["alvo_ativo"] = (nos.classe[cB.alvo] == "Satélite ativo").to_numpy()
resB = pd.DataFrame([{"k fragmentos": k,
                      "conjunções": (cB.frag < k).sum(),
                      "objetos alcançados": cB[cB.frag < k].alvo.nunique(),
                      "ativos alcançados": cB[(cB.frag < k) & cB.alvo_ativo].alvo.nunique(),
                      "ΔL na rede (%)": 100 * ((cB.frag < k).sum() - graus[PZ]) / L}
                     for k in [10, 25, 50, 100, 200]]).set_index("k fragmentos")

fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
sc = ax[0].scatter(graus[pais_A], alcance_A, c=nos.altitude_km[pais_A], cmap="viridis", s=40, edgecolor="k", lw=0.3)
plt.colorbar(sc, ax=ax[0], label="Altitude do objeto-pai (km)")
ax[0].set(xlabel="Grau do objeto antes da ruptura", ylabel=f"Objetos a < {DELTA_D:.0f} km dos {K_A} fragmentos",
          title=f"O grau prevê o alcance da nuvem (ρ = {rho:.2f})")
ax[1].plot(resB.index, resB["objetos alcançados"], "o-", color="#222", label="Objetos alcançados")
ax[1].plot(resB.index, resB["ativos alcançados"], "o-", color=CORES["Satélite ativo"], label="... dos quais satélites ativos")
ax[1].axhline(graus[PZ], color="#e4572e", ls="--", lw=1)
ax[1].text(200, graus[PZ] + 3, "grau original do nó", color="#e4572e", ha="right")
ax[1].set(xlabel="Nº de fragmentos k", ylabel="Objetos", title=f"Ruptura de {nos.nome[PZ]}")
ax[1].legend(frameon=False)
alt_alvos = nos.altitude_km[cB.alvo]
ax[2].hist(alt_alvos, bins=np.arange(250, 1001, 12.5), color="#e0a100")
ax[2].axvline(nos.altitude_km[PZ], color="k", ls="--", lw=1)
ax[2].set(xlabel="Altitude dos objetos alcançados (km)", ylabel="Conjunções em 24 h",
          title="A nuvem contamina faixas vizinhas")
fig.tight_layout(); fig.savefig(FIG / "07_fragmentacao.png", dpi=160); plt.close(fig)

print(f"Experimento A: Spearman(grau, objetos alcançados) = {rho:.2f} (p = {pval:.1e})")
print(f"Experimento B — {nos.nome[PZ]} (grau {graus[PZ]}):")
mostrar(resB.style.format({"ΔL na rede (%)": "{:+.2f}"}))
print(f"Altitude dos objetos alcançados (5%–95%): {alt_alvos.quantile(.05):.0f}–{alt_alvos.quantile(.95):.0f} km")

# --- Experimento C: cascata em gerações diárias, 100 fragmentos por ruptura ---
K_C, D_HITS = 100, [0.1, 0.2, 0.5, 1.0]

def exp_C():
    partes = []
    for d in D_HITS:
        r = cascata(sats, int(idx[PZ]), JD0, K_C, d, 4, np.random.default_rng(SEMENTE), max_frag=9000)
        r.insert(0, "d_hit", d)
        partes.append(r)
    return pd.concat(partes, ignore_index=True)

casc = com_cache("cascata_expC.csv", exp_C)
casc["R"] = casc.atingidos / casc.rupturas_ativas          # nº de reprodução da geração

# impactos de 1ª geração por fragmento (exp. B) em função do raio: ajuste hits ≈ A·d²
hv = cB[cB.v_rel >= 1.0]
ds = np.logspace(np.log10(0.3), np.log10(5), 30)
hits = np.array([(hv.d_min < d).sum() for d in ds]) / K_B
A_fit = np.sum(hits * ds ** 2) / np.sum(ds ** 4)            # mínimos quadrados
d_crit = lambda k: 1 / np.sqrt(A_fit * k)                    # R = k·A·d² = 1

print(f"Taxa ajustada: A = {A_fit:.2f} impactos por fragmento por km² por dia")

fig, ax = plt.subplots(1, 2, figsize=(12, 4.4))
kk = np.logspace(1, 3.5, 50)
ax[0].loglog(kk, d_crit(kk), color="#222")
ax[0].fill_between(kk, d_crit(kk), 10, color="#e4572e", alpha=0.15)
ax[0].fill_between(kk, 0.01, d_crit(kk), color="#2a78d6", alpha=0.12)
ax[0].text(300, 1.5, "supercrítico (R > 1)\ncascata cresce", color="#b23c1d", ha="center")
ax[0].text(40, 0.06, "subcrítico (R < 1)\ncascata se extingue", color="#1f5aa3", ha="center")
ax[0].set(xlabel="Fragmentos por ruptura (k)", ylabel="Raio de impacto crítico (km)", ylim=(0.02, 6),
          title="Fronteira crítica R = k·A·d² = 1")
for d in D_HITS:
    s = casc[casc.d_hit == d]
    ax[1].plot(np.r_[0, s.geracao], np.r_[1, s.destruidos_acum], "o-", label=f"d_hit = {d} km (R₁ = {s.R.iloc[0]:.1f})")
ax[1].set(xlabel="Geração (dias após a ruptura inicial)", ylabel="Objetos destruídos (acumulado)", yscale="log",
          title=f"Cascata a partir de {nos.nome[PZ]} (k = {K_C})")
ax[1].legend(frameon=False, loc="upper left")
fig.tight_layout(); fig.savefig(FIG / "08_cascata.png", dpi=160); plt.close(fig)

mostrar(casc.style.format({"R": "{:.2f}", "d_hit": "{:.1f}"}))
print(f"Raio de impacto crítico para k = {K_C} em 1 dia: {d_crit(K_C) * 1000:.0f} m")

# extrapolação para um raio físico de colisão de 5 m
por_ano = A_fit * 0.005 ** 2 * 365
print(f"Raio de 5 m: {por_ano * 1000:.1f} colisões secundárias por ano para uma nuvem de 1000 fragmentos")
for k in [100, 1000]:
    print(f"  tempo até R = 1 com k = {k}: {1 / (k * A_fit * 0.005 ** 2):,.0f} dias")

def matriz_mistura(rot_i, rot_j):
    """Matriz e[a, b] = fração das pontas de aresta que ligam a categoria a à categoria b."""
    e = pd.crosstab(np.r_[rot_i, rot_j], np.r_[rot_j, rot_i])
    return e / e.values.sum()

def assortatividade(rot_i, rot_j):
    """Coeficiente de Newman para um atributo categórico: r = (Σ e_aa − Σ q_a²) / (1 − Σ q_a²)."""
    e = matriz_mistura(rot_i, rot_j)
    q = e.sum(axis=1).to_numpy()
    return (np.trace(e.to_numpy()) - q @ q) / (1 - q @ q)

ai, aj = arestas.norad_i.to_numpy(), arestas.norad_j.to_numpy()
tab["faixa_100km"] = (tab.altitude_km // 100 * 100).astype(int)
rngp = np.random.default_rng(SEMENTE)
linhas = []
for nome, col in [("Classe do objeto", "classe"), ("Status (ativo/inativo)", "status"),
                  ("País / organização", "pais"), ("Constelação (só payloads)", "constelacao"),
                  ("Faixa de altitude (100 km)", "faixa_100km")]:
    s = tab[col]
    r = assortatividade(s[ai].to_numpy(), s[aj].to_numpy())
    # nulo: rótulos embaralhados entre os nós, mantendo a topologia
    nulos = []
    for _ in range(30):
        sp = pd.Series(rngp.permutation(s.to_numpy()), index=s.index)
        nulos.append(assortatividade(sp[ai].to_numpy(), sp[aj].to_numpy()))
    linhas.append({"atributo": nome, "r": r, "z": (r - np.mean(nulos)) / np.std(nulos)})
for nome, s in [("Grau", graus), ("Altitude média", nos.altitude_km), ("Inclinação", nos.inclinacao_deg)]:
    r = np.corrcoef(np.r_[s[ai], s[aj]], np.r_[s[aj], s[ai]])[0, 1]     # correlação de Pearson nas pontas
    linhas.append({"atributo": nome + " (numérico)", "r": r, "z": np.nan})
mostrar(pd.DataFrame(linhas).set_index("atributo").style.format({"r": "{:+.3f}", "z": "{:.0f}"}, na_rep="—"))

fig, ax = plt.subplots(1, 2, figsize=(13, 4.6), gridspec_kw={"width_ratios": [1, 1.3]})

# mistura por classe: observado / esperado se as arestas ligassem pontas ao acaso
e_cl = matriz_mistura(tab.classe[ai].to_numpy(), tab.classe[aj].to_numpy()).loc[CLASSES, CLASSES]
q = e_cl.sum(axis=1)
razao = e_cl / np.outer(q, q)
ax[0].imshow(np.log2(razao), cmap="RdBu_r", vmin=-2, vmax=2)
ax[0].set_xticks(range(4), CLASSES, rotation=25, ha="right"); ax[0].set_yticks(range(4), CLASSES)
for i in range(4):
    for j in range(4):
        ax[0].text(j, i, f"{razao.iloc[i, j]:.2f}", ha="center", va="center")
ax[0].set_title("Mistura por classe (observado / esperado)"); ax[0].grid(False)

# exposição: conjunções de cada constelação com lixo de cada origem, por 1000 satélites
classe_i, classe_j = tab.classe[ai].to_numpy(), tab.classe[aj].to_numpy()
lixo = ["Detrito", "Corpo de foguete"]
m1 = (classe_i == "Satélite ativo") & np.isin(classe_j, lixo)
m2 = (classe_j == "Satélite ativo") & np.isin(classe_i, lixo)
expo = pd.DataFrame({"sat": np.r_[ai[m1], aj[m2]], "lixo": np.r_[aj[m1], ai[m2]]})
expo["constelacao"] = nos.constelacao[expo.sat].to_numpy()
expo["origem"] = nos.origem[expo.lixo].to_numpy()
ativos = nos[nos.classe == "Satélite ativo"]
top_co = ativos.constelacao.value_counts().drop("Outros").index[:8]
top_or = expo.origem.value_counts().index[:8]
n_sat = ativos.constelacao.value_counts()[top_co]
mat = pd.crosstab(expo.constelacao, expo.origem).reindex(index=top_co, columns=top_or, fill_value=0)
mat = mat.div(n_sat, axis=0) * 1000
ax[1].imshow(mat, cmap="YlOrRd", aspect="auto")
ax[1].set_xticks(range(8), top_or, rotation=30, ha="right")
ax[1].set_yticks(range(8), [f"{c} (n={n_sat[c]:,})" for c in top_co])
for i in range(8):
    for j in range(8):
        ax[1].text(j, i, f"{mat.iloc[i, j]:.0f}", ha="center", va="center", fontsize=9)
ax[1].set_title("Conjunções com lixo por 1000 satélites, por origem"); ax[1].grid(False)
fig.tight_layout(); fig.savefig(FIG / "09_assortatividade.png", dpi=160); plt.close(fig)

print("Fração das arestas por par de classes (%):"); mostrar((100 * e_cl).style.format("{:.1f}"))
print("Conjunções com lixo por 1000 satélites ativos:")
mostrar((expo.constelacao.value_counts()[top_co] / n_sat * 1000).to_frame("por 1000").T.style.format("{:.0f}"))
starlink_i = (tab.constelacao[ai] == "Starlink").to_numpy()
starlink_j = (tab.constelacao[aj] == "Starlink").to_numpy()
print(f"Arestas Starlink–Starlink: {100 * (starlink_i & starlink_j).mean():.0f}% de todas")
print("Participação nas conjunções lixo–ativo: " +
      ", ".join(f"{o} {100 * v:.0f}%" for o, v in expo.origem.value_counts(normalize=True).head(4).items()))

# Exportação: rede completa para o Gephi (GEXF) e métricas por nó
for col in ["grau", "pagerank", "intermediacao", "ativos_vizinhos", "comunidade"]:
    nx.set_node_attributes(G, tab[col].astype(float).to_dict(), col)
nx.write_gexf(G, PROC / "rede_lixo_espacial.gexf")
tab.drop(columns="norad").to_csv(PROC / "nos_metricas.csv")

