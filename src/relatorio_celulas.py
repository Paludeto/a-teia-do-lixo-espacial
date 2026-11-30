# Fonte do notebook relatorio.ipynb (formato "percent"). Gerar com: python src/gerar_notebook.py

# %% [markdown]
# # A Teia do Lixo Espacial
# ## Risco de colisão orbital e a Síndrome de Kessler na órbita baixa da Terra
#
# **Ciência das Redes: Projeto Final** · UTFPR, Campus Curitiba · Prof. Ricardo Lüders
# **Autores:** Gabriel Paludeto · Julia Romanetto dos Santos
#
# > **Declaração de uso de inteligência artificial.** Utilizamos inteligência artificial, com o modelo Claude Fable 5.2 da Anthropic, como auxílio na geração do código e da metodologia deste trabalho. O modelo **Gemini 4 Neon, esforço High**, foi utilizado para ajudar na formatação do relatório.
#
# ### Resumo
#
# Neste trabalho, a órbita baixa da Terra (LEO) é representada como uma rede ponderada de proximidade orbital. A rede reúne 50.676 conjunções a menos de 5 km, observadas em uma janela de 24 horas entre os 27.216 objetos catalogados no CelesTrak com elementos orbitais públicos. Analisamos centralidades, comunidades, robustez, fragmentação física, cascata de Kessler e assortatividade. Os resultados mostram que o risco não se concentra em poucos hubs isolados, mas em camadas específicas de altitude, como as megaconstelações entre 450 e 500 km e o cinturão de detritos entre 750 e 900 km. Além disso, a reação em cadeia apresenta um limiar crítico bem definido.

# %% [markdown]
# ## 1. Introdução
#
# A maioria dos detritos espaciais, como satélites inativos, corpos de foguete e fragmentos, e dos satélites operacionais orbita a Terra a mais de 27.000 km/h em altitudes abaixo de 2.000 km. Em 1978, Donald Kessler demonstrou que, acima de uma densidade crítica, colisões geram fragmentos capazes de desencadear novos impactos em cadeia. Esse fenômeno é conhecido como **Síndrome de Kessler**.
#
# Para investigar esse risco sob a ótica da Ciência das Redes, modelamos os objetos catalogados como nós e as aproximações críticas como arestas ponderadas. O estudo responde a quatro perguntas:
#
# 1. **"Paciente zero":** quais são os principais objetos passivos de risco?
# 2. **Comunidades orbitais:** o risco se distribui de forma homogênea ou se concentra em faixas específicas de altitude e inclinação?
# 3. **Cascata de Kessler:** como a rede responde à fragmentação de um paciente zero em *k* pedaços e qual é o limiar crítico de propagação?
# 4. **Assortatividade:** o risco se mistura ou se segrega por classe de objeto, país e constelação?

# %% [markdown]
# ## 2. Metodologia
#
# ### 2.1 Dados e definição da rede
#
# Os elementos orbitais GP/TLE e os metadados do catálogo SATCAT foram coletados no **CelesTrak** em 14/11/2026 (`src/coleta.py`). Filtramos a base para manter apenas objetos em LEO com apogeu inferior a 2.000 km, perigeu superior a 150 km, TLE com idade máxima de 10 dias e registro não reentrado no SATCAT, somando **27.216 objetos**. Cada nó recebe atributos de classe, status operacional, país ou organização, constelação, evento de origem e parâmetros orbitais. As classes consideradas são satélite ativo, satélite inativo, corpo de foguete e detrito.
#
# A rede é modelada como um grafo não direcionado ponderado $G = (V, E)$, avaliado na janela de 24 horas entre 14/11/2026 às 12:00 UTC e 15/11/2026 às 12:00 UTC. Existe uma aresta entre dois objetos quando a distância mínima $d_{\min}$ fica abaixo de $\Delta d = 5$ km e a velocidade relativa satisfaz $v_{\text{rel}} \ge 0{,}1$ km/s. Esse corte de velocidade descarta pares acoplados ou em voo de formação. O peso da aresta é definido por $w_{ij} = 1 / \max(d_{\min},\, 0{,}1\text{ km})$, refletindo a severidade da conjunção.
#
# ### 2.2 Propagação orbital e triagem de conjunções
#
# Para evitar a comparação direta de 370 milhões de pares por instante, propagamos todos os objetos com **SGP4** em passos de 20 s (`src/conjuncoes.py`). Em cada instante, uma árvore *k-d* seleciona candidatos próximos e, ao redor de cada amostra, linearizamos o movimento relativo para obter $d_{\min}$ e $v_{\text{rel}}$ em forma fechada. Armazenamos todos os pares até 10 km para estudar a sensibilidade ao limiar.
#
# ### 2.3 Protocolo analítico e simulações
#
# Sobre o grafo, executamos seis frentes de análise em Python com `sgp4`, `scipy`, `pandas`, `NetworkX` e `matplotlib`:
# - **Propriedades topológicas e sensibilidade:** comparação com o modelo aleatório de Erdős–Rényi e variação do limiar $\Delta d$ entre 0,25 e 10 km.
# - **Centralidades:** grau, PageRank ponderado, intermediação aproximada e número de vizinhos ativos, restringindo a busca pelo paciente zero a objetos passivos.
# - **Comunidades:** partição via algoritmo de Louvain, validada contra um modelo nulo de configuração.
# - **Robustez:** remoção progressiva de nós de forma aleatória, dirigida por centralidade e restrita a objetos passivos.
# - **Fragmentação e cascata:** simulação física (`src/cascata.py`) com impulsos aleatórios de mediana igual a 80 m/s, seguida de cascata em gerações diárias controlada pelo raio de impacto $d_{\text{hit}}$.
# - **Assortatividade:** coeficientes de Newman validados por permutação e matrizes de mistura por classe e constelação.

# %%
import sys, warnings
from pathlib import Path
sys.path.insert(0, "src")
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import networkx as nx
import matplotlib.pyplot as plt
from scipy import sparse, stats
from scipy.sparse.csgraph import connected_components
from IPython.display import display

from construir_rede import EPOCA_REF, JANELA_H, jd_ref
from conjuncoes import satrecs_do_catalogo
from cascata import fragmentar, conjuncoes_dos_fragmentos, cascata

PROC, FIG = Path("data/processed"), Path("figures")
FIG.mkdir(exist_ok=True)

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

# %% [markdown]
# ## 3. Resultados e Discussão
#
# ### 3.1 População orbital e propriedades globais da rede

# %%
comp = nos.groupby("classe").agg(objetos=("norad", "size"), alt_mediana_km=("altitude_km", "median")).loc[CLASSES]
comp["%"] = 100 * comp.objetos / N
display(comp.style.format({"alt_mediana_km": "{:.0f}", "%": "{:.1f}"}))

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
fig.tight_layout(); fig.savefig(FIG / "01_populacao.png", dpi=160); plt.show()

# %%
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
display(props.to_frame("valor").style.format("{:,.3f}"))

fig, ax = plt.subplots(1, 2, figsize=(12, 4.2))
ks = np.arange(1, graus.max() + 1)
ax[0].loglog(ks, [(graus >= k).mean() for k in ks], "o", ms=4, color="#222", label="Rede orbital")
ax[0].loglog(ks, stats.poisson.sf(ks - 1, k_med), "--", color="#999", label=f"Poisson (⟨k⟩ = {k_med:.2f})")
ax[0].set(xlabel="Grau k", ylabel="P(K ≥ k)", ylim=(2e-5, 1.5), title="Distribuição de grau (CCDF)")
ax[0].legend(frameon=False)
ax[1].hist(arestas.v_rel, bins=60, color="#2a78d6", alpha=0.85)
ax[1].axvline(arestas.v_rel.median(), color="#222", ls="--", lw=1)
ax[1].set(xlabel="Velocidade relativa no ponto de maior aproximação (km/s)", ylabel="Arestas",
          title="Velocidade relativa das conjunções")
fig.tight_layout(); fig.savefig(FIG / "02_propriedades.png", dpi=160); plt.show()
print(f"Velocidade relativa mediana: {arestas.v_rel.median():.1f} km/s "
      f"| arestas acima de 10 km/s: {100 * (arestas.v_rel > 10).mean():.0f}%")

# %%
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

fig, ax = plt.subplots(figsize=(7, 4))
ax.plot(sens.delta_d, sens.S, "o-", ms=3, color="#222", label="Rede orbital")
ax.plot(sens.delta_d, sens.S_ER, "--", color="#999", label="Erdős–Rényi com o mesmo ⟨k⟩")
ax.axvline(d_critico, color="#e4572e", lw=1, ls=":")
ax.text(d_critico + 0.15, 0.02, f"⟨k⟩ = 1 em Δd ≈ {d_critico:.1f} km", color="#e4572e")
ax.axvline(DELTA_D, color="#2a78d6", lw=1)
ax.set(xlabel="Limiar Δd (km)", ylabel="Fração dos nós na componente gigante (S)",
       title="Surgimento da componente gigante")
ax.legend(frameon=False, loc="center right")
fig.tight_layout(); fig.savefig(FIG / "03_limiar.png", dpi=160); plt.show()
display(sens[sens.delta_d.isin([1, 2, 3, 5, 10])].set_index("delta_d"))

# %% [markdown]
# A maior parte da população catalogada é composta por satélites ativos e detritos. Os satélites ativos somam 59% dos nós, com mediana de altitude em 475 km devido às megaconstelações. Os detritos representam 33% do catálogo e têm mediana em 843 km, altitude em que o arrasto atmosférico é fraco demais para promover decaimento rápido. O mapa orbital destaca corredores preferenciais de inclinação em 53° para a Starlink, entre 97° e 99° nas órbitas heliossíncronas e entre 65° e 83° no legado soviético.
#
# A rede resultante é esparsa, com 50.676 arestas e grau médio de 3,72. A componente gigante reúne 74% dos nós, enquanto 17% permanecem isolados. Um grafo de Erdős–Rényi equivalente teria 97% dos nós na componente gigante e distância média de 7,8. Já a rede orbital apresenta menor conectividade global, com distância média de 9,7 e diâmetro de pelo menos 50. Sua distribuição de graus é muito mais larga, com razão variância/média de 6,52 e grau máximo de 47. Ainda assim, a cauda sofre um corte acentuado perto do grau 40, afastando-se de uma lei de potência. O agrupamento médio é mínimo, de 0,003, o que condiz com cruzamentos rápidos entre planos distintos. Além disso, os encontros são hipervelozes, com mediana de 12,2 km/s e 67% das arestas acima de 10 km/s.
#
# Ao variar o limiar $\Delta d$, o grau médio cresce quadraticamente e cruza $\langle k \rangle = 1$ perto de 3 km. Por causa da heterogeneidade espacial, a componente gigante surge antes do limiar aleatório, já com 6,7% dos nós em $\Delta d = 2$ km, e satura mais lentamente. A escolha de 5 km posiciona a rede acima da transição de percolação e longe da saturação.

# %% [markdown]
# ### 3.2 Centralidades e identificação do "paciente zero"

# %%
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
display(tab.sort_values("pagerank", ascending=False)[cols].head(10).style.format(fmt))

# paciente zero: objeto SEM capacidade de manobra com mais satélites ativos vizinhos
passivos = tab[tab.classe != "Satélite ativo"]
top_pz = passivos.sort_values(["ativos_vizinhos", "pagerank"], ascending=False)[cols].head(10)
print("Candidatos a paciente zero (objetos passivos):")
display(top_pz.style.format(fmt))
PZ = top_pz.index[0]
print(f"Paciente zero escolhido: {nos.nome[PZ]} (NORAD {PZ})")

# %%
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
ax[0].set(ylabel="% dos objetos", title="Quem são os hubs?"); ax[0].grid(False)
ax[0].legend(frameon=False, fontsize=8)

faixas = np.arange(250, 1601, 25)
porf = tab.groupby(pd.cut(tab.altitude_km, faixas, labels=faixas[:-1]), observed=False).grau.agg(["size", "mean"])
ax[1].bar(faixas[:-1], porf["size"], width=25, align="edge", color="#cfd6e4")
ax[1].set(xlabel="Altitude média (km)", ylabel="Objetos por faixa de 25 km", yscale="log",
          title="Onde o risco se concentra")
ax2 = ax[1].twinx(); ax2.grid(False); ax2.spines["right"].set_visible(True)
ax2.plot(faixas[:-1] + 12.5, porf["mean"], color="#e4572e", lw=1.8)
ax2.set_ylabel("Grau médio na faixa", color="#e4572e")
fig.tight_layout(); fig.savefig(FIG / "04_centralidades.png", dpi=160); plt.show()

faixa = tab.index[(tab.altitude_km >= 450) & (tab.altitude_km < 500)]
dentro = arestas.norad_i.isin(faixa) & arestas.norad_j.isin(faixa)
print(f"Faixa 450–500 km: {100 * len(faixa) / N:.0f}% dos nós, grau médio {tab.grau[faixa].mean():.1f}, "
      f"{100 * dentro.mean():.0f}% das arestas")

# %%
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
fig.tight_layout(); fig.savefig(FIG / "10_ego_paciente_zero.png", dpi=160); plt.show()

# %% [markdown]
# A faixa de 450 a 500 km concentra a principal região de risco topológico. Ela abriga 37% dos objetos e 69% das arestas, com grau médio de 7,0, quase o dobro da média global. No topo do PageRank predominam satélites ativos em órbitas heliossíncronas próximas a 97° que cruzam continuamente os planos da Starlink.
#
# Entre os objetos passivos, incapazes de manobrar, o principal **paciente zero** é o **COSMOS 1862**, registro NORAD 18152. Trata-se de um satélite soviético inativo lançado em 1987, a 466 km de altitude e 82,5° de inclinação, cujos 39 vizinhos são todos satélites ativos.
#
# As métricas evidenciam papéis estruturais distintos. No top 1% por PageRank, 88% dos nós são satélites ativos. Já no top 1% por intermediação, os detritos alcançam 44%. Mesmo com grau menor, suas órbitas excêntricas atravessam várias altitudes e funcionam como pontes entre camadas.

# %% [markdown]
# ### 3.3 Comunidades orbitais

# %%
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
display(pd.DataFrame(linhas).set_index("comunidade").style.format(
    {"altitude mediana (km)": "{:.0f}", "IQR altitude (km)": "{:.0f}", "inclinação modal (°)": "{:.0f}",
     "grau médio": "{:.1f}"}))

# %%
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
fig.tight_layout(); fig.savefig(FIG / "05_comunidades.png", dpi=160); plt.show()

# %% [markdown]
# O algoritmo de Louvain identificou estrutura modular genuína na rede ponderada, com modularidade $Q = 0{,}692$ contra $0{,}476$ no modelo nulo de configuração. As 43 comunidades com 30 nós ou mais cobrem 73% do catálogo. A partição é regida pela mecânica orbital: a comunidade explica 72% da variância de altitude e 37% da inclinação, mas apenas 1% da orientação do plano orbital, medida pelo RAAN. Logo, as comunidades correspondem a **cascas de altitude**.
#
# Emergem dois regimes opostos. O primeiro reúne **camadas de megaconstelações**, de C0 a C4, com 1.300 a 2.200 nós e 97% a 98% de satélites ativos, em cascas de apenas 0 a 3 km de espessura em torno de 463 a 483 km. O segundo regime corresponde a **nuvens de detritos**, nas comunidades C5, C7 e C9 a C11, com cerca de 70% a 80% de detritos espaciais. Elas formam cascas espessas entre 770 e 860 km, com inclinação próxima a 99° e grau médio de 2,6 a 2,8, associadas sobretudo ao teste do Fengyun-1C e a estágios de foguete.

# %% [markdown]
# ### 3.4 Robustez e percolação

# %%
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
fig.tight_layout(); fig.savefig(FIG / "06_robustez.png", dpi=160); plt.show()

def f_critico(S):
    """Menor % de nós removidos que deixa a componente gigante com menos de 1% da rede."""
    abaixo = np.flatnonzero(np.nan_to_num(S, nan=1.0) < 0.01)
    return 100 * fracoes[abaixo[0]] if len(abaixo) else np.nan

display(pd.DataFrame({"S após remover 10%": {k: S[10] for k, S in curvas.items()},
                      "S mínimo": {k: np.nanmin(S) for k, S in curvas.items()},
                      "f crítico (S < 1%) em % de N": {k: f_critico(S) for k, S in curvas.items()}}))
kappa = (graus ** 2).mean() / k_med
print(f"Critério de Molloy–Reed: f_c aleatório teórico = {100 * (1 - 1 / (kappa - 1)):.0f}%")

# %% [markdown]
# A análise de robustez mostra que a rede resiste bem a falhas aleatórias. A componente gigante persiste mesmo após a remoção de metade dos nós, em concordância com o limiar teórico de 89% previsto pelo critério de Molloy–Reed. Sob ataque dirigido, a fragmentação ocorre mais cedo, mas ainda exige remover uma parcela elevada da rede: 27% dos nós por grau e 40% por PageRank. Isso confirma a ausência da fragilidade extrema típica de redes livres de escala, pois os hubs formam camadas densas inteiras em vez de poucos nós isolados.
#
# No cenário realista de remoção ativa restrita a objetos passivos, retirar os passivos mais conectados derruba a componente gigante rapidamente ao eliminar pontes entre camadas. Contudo, a curva estabiliza em 0,38 mesmo após a remoção de todos os objetos passivos catalogados. A camada de satélites ativos sustenta sua própria componente conectada.

# %% [markdown]
# ### 3.5 Fragmentação e cascata de Kessler

# %%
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
fig.tight_layout(); fig.savefig(FIG / "07_fragmentacao.png", dpi=160); plt.show()

print(f"Experimento A: Spearman(grau, objetos alcançados) = {rho:.2f} (p = {pval:.1e})")
print(f"Experimento B — {nos.nome[PZ]} (grau {graus[PZ]}):")
display(resB.style.format({"ΔL na rede (%)": "{:+.2f}"}))
print(f"Altitude dos objetos alcançados (5%–95%): {alt_alvos.quantile(.05):.0f}–{alt_alvos.quantile(.95):.0f} km")

# %%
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

fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
ax[0].loglog(ds, hits, "o", ms=4, color="#222", label="Simulação (1ª geração)")
ax[0].loglog(ds, A_fit * ds ** 2, "--", color="#e4572e", label=f"A·d², A = {A_fit:.2f} km⁻²·dia⁻¹")
ax[0].set(xlabel="Raio de impacto d_hit (km)", ylabel="Impactos por fragmento por dia",
          title="Taxa de impactos × raio de impacto")
ax[0].set_xticks([0.3, 0.5, 1, 2, 5], ["0,3", "0,5", "1", "2", "5"]); ax[0].minorticks_off()
ax[0].legend(frameon=False)
kk = np.logspace(1, 3.5, 50)
ax[1].loglog(kk, d_crit(kk), color="#222")
ax[1].fill_between(kk, d_crit(kk), 10, color="#e4572e", alpha=0.15)
ax[1].fill_between(kk, 0.01, d_crit(kk), color="#2a78d6", alpha=0.12)
ax[1].text(300, 1.5, "supercrítico (R > 1)\ncascata cresce", color="#b23c1d", ha="center")
ax[1].text(40, 0.06, "subcrítico (R < 1)\ncascata se extingue", color="#1f5aa3", ha="center")
ax[1].set(xlabel="Fragmentos por ruptura (k)", ylabel="Raio de impacto crítico (km)", ylim=(0.02, 6),
          title="Fronteira crítica R = k·A·d² = 1")
for d in D_HITS:
    s = casc[casc.d_hit == d]
    ax[2].plot(np.r_[0, s.geracao], np.r_[1, s.destruidos_acum], "o-", label=f"d_hit = {d} km (R₁ = {s.R.iloc[0]:.1f})")
ax[2].set(xlabel="Geração (dias após a ruptura inicial)", ylabel="Objetos destruídos (acumulado)", yscale="log",
          title=f"Cascata a partir de {nos.nome[PZ]} (k = {K_C})")
ax[2].legend(frameon=False, loc="lower right")
fig.tight_layout(); fig.savefig(FIG / "08_cascata.png", dpi=160); plt.show()

display(casc.style.format({"R": "{:.2f}", "d_hit": "{:.1f}"}))
print(f"Raio de impacto crítico para k = {K_C} em 1 dia: {d_crit(K_C) * 1000:.0f} m")

# extrapolação para um raio físico de colisão de 5 m
por_ano = A_fit * 0.005 ** 2 * 365
print(f"Raio de 5 m: {por_ano * 1000:.1f} colisões secundárias por ano para uma nuvem de 1000 fragmentos")
for k in [100, 1000]:
    print(f"  tempo até R = 1 com k = {k}: {1 / (k * A_fit * 0.005 ** 2):,.0f} dias")

# %% [markdown]
# No Experimento A, simulamos 40 objetos passivos com 50 fragmentos cada. O grau pré-ruptura correlacionou-se fortemente com o número de objetos alcançados pela nuvem, atingindo Spearman $\rho = 0{,}72$. Esse resultado valida o uso do grau na rede intacta para identificar candidatos a paciente zero. No Experimento B, a ruptura do COSMOS 1862 amplia seu alcance de 39 vizinhos para 525 objetos com 50 fragmentos e **1.579 objetos** com 200 fragmentos. Desse total, 1.457 são satélites ativos, cerca de 9% da frota operacional. A nuvem espalha conjunções por mais de 100 km de altitude, entre 460 e 572 km. Ainda assim, uma ruptura isolada altera pouco a topologia global, acrescentando 5% de arestas.
#
# Na simulação multigeracional do Experimento C, a taxa de impactos por fragmento segue a dependência quadrática esperada do raio de impacto, com taxa ajustada $A \approx 0{,}52\text{ km}^{-2}\cdot\text{dia}^{-1}$. Modelando o processo de ramificação pelo número de reprodução $R = k A d_{\text{hit}}^2 T$, obtém-se um **raio crítico de aproximadamente 139 m** para $k = 100$ fragmentos por ruptura em uma janela de um dia. A simulação reproduz essa transição de limiar. Com raio de 100 m, a cascata se extingue após destruir 5 objetos. Acima do limiar, ela cresce exponencialmente, atingindo 33 objetos em quatro dias para 200 m, 643 em três dias para 500 m e 1.267 em dois dias para 1 km. Ao extrapolar $R$ para um raio físico combinado de 5 m, sem manobras evasivas, uma nuvem de 1.000 fragmentos geraria cerca de 4,7 colisões secundárias por ano. Nessa escala física, o tempo para alcançar $R = 1$ passa a meses ou anos, chegando a cerca de 2 anos para 100 fragmentos e 77 dias para 1.000 fragmentos.

# %% [markdown]
# ### 3.6 Assortatividade e segregação de risco

# %%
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
display(pd.DataFrame(linhas).set_index("atributo").style.format({"r": "{:+.3f}", "z": "{:.0f}"}, na_rep="—"))

# %%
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
fig.tight_layout(); fig.savefig(FIG / "09_assortatividade.png", dpi=160); plt.show()

print("Fração das arestas por par de classes (%):"); display((100 * e_cl).style.format("{:.1f}"))
print("Conjunções com lixo por 1000 satélites ativos:")
display((expo.constelacao.value_counts()[top_co] / n_sat * 1000).to_frame("por 1000").T.style.format("{:.0f}"))
starlink_i = (tab.constelacao[ai] == "Starlink").to_numpy()
starlink_j = (tab.constelacao[aj] == "Starlink").to_numpy()
print(f"Arestas Starlink–Starlink: {100 * (starlink_i & starlink_j).mean():.0f}% de todas")
print("Participação nas conjunções lixo–ativo: " +
      ", ".join(f"{o} {100 * v:.0f}%" for o, v in expo.origem.value_counts(normalize=True).head(4).items()))

# %% [markdown]
# Todos os atributos categóricos exibem assortatividade positiva estatisticamente significativa, com escores $z$ superiores a 90. Os valores mais altos ocorrem para faixa de altitude, com 0,75, e status operacional, com 0,68, enquanto país apresenta o menor valor, de 0,24. Como variável contínua, a altitude atinge 0,96 e induz a segregação dos demais atributos. Há duas exceções relevantes: o grau é neutro, com 0,002, e a inclinação é disassortativa, com $-0{,}18$, pois as conjunções ocorrem no cruzamento entre planos distintos.
#
# Consequentemente, satélites ativos encontram sobretudo outros satélites ativos, somando 71% das arestas, dos quais 52% são pares Starlink–Starlink. Detritos encontram detritos em 13% das arestas, valor 3,6 vezes superior ao esperado ao acaso. Restam apenas 8% para pares ativo–detrito, próximo de um quarto do esperado. Apesar dessa segregação, a exposição ao lixo espacial, somando detritos e corpos de foguete por 1.000 satélites, varia cerca de sete vezes entre as principais constelações. Planet e Starlink registram 145 e 156 conjunções diárias por operar abaixo das nuvens principais, contra 801 na Kuiper e 1.022 na Qianfan. O teste antissatélite do **Fengyun-1C**, com 15%, e estágios do **CZ-6A**, com 14%, lideram as conjunções lixo–ativo.

# %% [markdown]
# ### 3.7 Discussão integrada
#
# Em conjunto, as descobertas indicam que o risco orbital é estrutural e organizado em camadas, não concentrado em objetos isolados. Embora os detritos apresentem grau médio mais baixo, suas órbitas excêntricas conectam cascas distintas. Assim, a remoção ativa de lixo atua principalmente no isolamento entre camadas e ajuda a limitar cascatas, enquanto o congestionamento nas megaconstelações exige coordenação e manobras entre operadores. O risco duradouro, porém, depende do tempo de residência orbital. A 465 km, o arrasto limpa fragmentos em poucos anos e os satélites ativos manobram. Entre 750 e 900 km, por outro lado, os detritos permanecem em órbita por séculos sem capacidade de manobra.

# %% [markdown]
# ## 4. Limitações e Conclusão
#
# ### 4.1 Limitações
#
# 1. **Precisão e janela temporal:** os TLEs apresentam erro posicional da ordem de 1 km e a análise cobre apenas um dia. Por isso, as arestas medem compartilhamento de espaço, não probabilidade calibrada de colisão.
# 2. **Manobras evasivas:** desvios operacionais de satélites ativos não constam nos dados, o que superestima o risco real em pares entre satélites ativos.
# 3. **Cobertura do catálogo:** apenas objetos rastreados acima de 10 cm com TLE público foram incluídos.
# 4. **Simplificação física:** o modelo de fragmentação desconsidera massa, área e arrasto atmosférico.
#
# ### 4.2 Conclusão
#
# A modelagem da órbita baixa como uma rede de 27.216 nós e 50.676 arestas responde às quatro questões propostas:
#
# 1. **Foco do risco e paciente zero:** o risco concentra-se na faixa de 450 a 500 km, que reúne 69% das arestas, tendo o satélite inativo **COSMOS 1862** como principal paciente zero passivo. Além disso, o grau na rede prevê o alcance da nuvem de fragmentos, com $\rho = 0{,}72$.
# 2. **Comunidades orbitais:** as comunidades da rede, com $Q = 0{,}69$, correspondem a cascas reais de altitude, separando megaconstelações densas de nuvens espessas de lixo.
# 3. **Reação em cadeia:** a cascata exibe transição crítica clara segundo $R = k A d_{\text{hit}}^2 T = 1$, com raio crítico de impacto próximo a 139 m em um dia para 100 fragmentos. Em condições reais, contudo, a dinâmica ocorre em escalas de meses a anos.
# 4. **Segregação do risco:** o risco segrega-se fortemente por altitude, gerando exposições muito desiguais ao lixo entre as constelações.
#
# Como a rede não é livre de escala e só colapsa após a remoção de mais de um quarto dos nós, remover poucos hubs não resolve o problema. Mitigar a Síndrome de Kessler exige combinar a remoção seletiva de detritos-ponte com a gestão coordenada nas camadas mais congestionadas.

# %%
# Exportação: rede completa para o Gephi (GEXF) e vizinhança interativa do paciente zero (pyvis)
for col in ["grau", "pagerank", "intermediacao", "ativos_vizinhos", "comunidade"]:
    nx.set_node_attributes(G, tab[col].astype(float).to_dict(), col)
nx.write_gexf(G, PROC / "rede_lixo_espacial.gexf")
tab.drop(columns="norad").to_csv(PROC / "nos_metricas.csv")

from pyvis.network import Network
net = Network(height="780px", width="100%", bgcolor="#0b1026", font_color="#e8e8f0", cdn_resources="in_line")
for n in H:
    d = H.nodes[n]
    net.add_node(int(n), label=d["nome"] if H.degree(n) > 8 or n == PZ else " ",
                 color="#ffffff" if n == PZ else CORES[d["classe"]], size=6 + 1.2 * G.degree(n),
                 title=f"{d['nome']} | {d['classe']} | {d['pais']} | {d['altitude_km']:.0f} km | grau {G.degree(n)}")
for u, v, d in H.edges(data=True):
    net.add_edge(int(u), int(v), value=float(d["weight"]), title=f"d_min = {d['d_min']:.2f} km, v_rel = {d['v_rel']:.1f} km/s")
net.barnes_hut(gravity=-4000, spring_length=90)
(FIG / "rede_paciente_zero.html").write_text(net.generate_html(), encoding="utf-8")
