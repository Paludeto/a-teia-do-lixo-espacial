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
# Os elementos orbitais GP/TLE e os metadados do catálogo SATCAT foram coletados no **CelesTrak** em 14/11/2026 por meio do módulo `src/coleta.py`. A coleta abrangeu o grupo `active`, famílias de detritos e buscas por nome como `R/B`, `DEB` e `COSMOS`. Filtramos a base para manter apenas objetos em LEO com apogeu inferior a 2.000 km, perigeu superior a 150 km, TLE com idade máxima de 10 dias e registro não reentrado no SATCAT. Dessa forma, obtivemos o catálogo completo com TLE público disponível, somando **27.216 objetos** e superando a amostra inicial de cerca de 500 objetos prevista na proposta. Cada nó recebe atributos de classe, status operacional, país ou organização, constelação, evento de origem, parâmetros orbitais e seção transversal de radar (RCS), esta disponível para 34% da base. As classes consideradas são satélite ativo, satélite inativo, corpo de foguete e detrito.
#
# A rede é modelada como um grafo não direcionado ponderado $G = (V, E)$, avaliado na janela de 24 horas entre 14/11/2026 às 12:00 UTC e 15/11/2026 às 12:00 UTC. Existe uma aresta entre dois objetos quando a distância mínima $d_{\min}$ fica abaixo de $\Delta d = 5$ km e a velocidade relativa satisfaz $v_{\text{rel}} \ge 0{,}1$ km/s. Esse corte de velocidade descarta pares acoplados ou em voo de formação. O peso da aresta é definido por $w_{ij} = 1 / \max(d_{\min},\, 0{,}1\text{ km})$, refletindo a severidade da conjunção com piso de 0,1 km.
#
# ### 2.2 Propagação orbital e triagem de conjunções
#
# Para evitar a comparação direta de 370 milhões de pares por instante, propagamos todos os objetos com **SGP4** vetorizado em passos de 20 s no módulo `src/conjuncoes.py`. Em cada instante, uma árvore *k-d* seleciona candidatos dentro de um raio de 175 km. Esse raio garante cobertura total para pares até 10 km, dada a velocidade relativa máxima de 16,5 km/s em LEO. Ao redor de cada amostra, linearizamos o movimento relativo no intervalo de $-10$ a $+10$ s para obter $d_{\min}$, o instante de máxima aproximação e $v_{\text{rel}}$ em forma fechada. Armazenamos todos os pares até 10 km para estudar a sensibilidade ao limiar.
#
# ### 2.3 Protocolo analítico e simulações
#
# Sobre o grafo, executamos seis frentes de análise em Python com `sgp4`, `scipy`, `pandas`, `NetworkX`, `matplotlib` e `pyvis`:
# - **Propriedades topológicas e sensibilidade:** comparação com o modelo aleatório de Erdős–Rényi e variação do limiar $\Delta d \in [0{,}25;\, 10]$ km.
# - **Centralidades:** cálculo de grau, força, PageRank ponderado, intermediação aproximada com 400 pivôs, *k-core* e número de vizinhos ativos, restringindo a busca pelo paciente zero a objetos passivos.
# - **Comunidades:** partição via algoritmo de Louvain, validada contra um modelo nulo de configuração e avaliada pela variância explicada $\eta^2$ dos parâmetros orbitais.
# - **Robustez e percolação:** remoção progressiva de nós de forma aleatória, em média de 10 execuções, dirigida por centralidade e restrita a objetos passivos.
# - **Fragmentação e cascata:** simulação física no módulo `src/cascata.py` com impulsos log-normais isotrópicos de mediana igual a 80 m/s, seguida de cascata em gerações diárias controlada pelo raio de impacto $d_{\text{hit}}$ para $v_{\text{rel}} \ge 1$ km/s.
# - **Assortatividade:** coeficientes de Newman validados por permutação nula e matrizes de mistura por classe, país e constelação.

# %%
import sys, warnings, time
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

DELTA_D = 5.0     # km  - limiar de proximidade crítica (aresta se d_min < DELTA_D)
V_MIN   = 0.1     # km/s - abaixo disso o par voa em formação / está acoplado (não é conjunção)
D_PISO  = 0.1     # km  - piso de d_min no peso (abaixo da precisão dos TLEs)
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

coorbitais = conj[(conj.d_min < DELTA_D) & (conj.v_rel < V_MIN)]
arestas = conj[(conj.d_min < DELTA_D) & (conj.v_rel >= V_MIN)].copy()
arestas["w"] = 1.0 / arestas.d_min.clip(lower=D_PISO)

ATRIBUTOS = ["nome", "classe", "tipo", "status", "pais", "constelacao", "origem", "tamanho",
             "altitude_km", "perigeu_km", "apogeu_km", "inclinacao_deg", "periodo_min"]
G = nx.Graph()
for linha in nos[["norad"] + ATRIBUTOS].to_dict("records"):
    G.add_node(linha.pop("norad"), **linha)
G.add_weighted_edges_from(zip(arestas.norad_i, arestas.norad_j, arestas.w))
for (u, v, d, vr) in zip(arestas.norad_i, arestas.norad_j, arestas.d_min, arestas.v_rel):
    G[u][v]["d_min"], G[u][v]["v_rel"] = d, vr

nos = nos.set_index("norad", drop=False)
print(f"Janela: {EPOCA_REF} UTC + {JANELA_H:.0f} h | Δd = {DELTA_D} km")
print(f"Nós: {G.number_of_nodes():,} | Arestas: {G.number_of_edges():,} "
      f"| pares co-orbitais descartados (v_rel < {V_MIN} km/s): {len(coorbitais)}")

# %% [markdown]
# ## 3. Resultados e Discussão
#
# ### 3.1 População orbital e propriedades globais da rede

# %%
comp = (nos.groupby("classe").agg(objetos=("norad", "size"), alt_mediana_km=("altitude_km", "median"),
                                  incl_mediana=("inclinacao_deg", "median"))
        .loc[CLASSES])
comp["%"] = 100 * comp.objetos / comp.objetos.sum()
display(comp)

fig, ax = plt.subplots(1, 2, figsize=(13, 4.2))
bins = np.arange(150, 2001, 25)
ax[0].hist([nos.altitude_km[nos.classe == c] for c in CLASSES], bins=bins, stacked=True,
           color=[CORES[c] for c in CLASSES], label=CLASSES)
ax[0].set(xlabel="Altitude média (km)", ylabel="Objetos por faixa de 25 km", yscale="log",
          title="Distribuição dos objetos em altitude")
ax[0].legend(frameon=False)
for c in ["Detrito", "Corpo de foguete", "Satélite inativo", "Satélite ativo"]:
    m = nos.classe == c
    ax[1].scatter(nos.inclinacao_deg[m], nos.altitude_km[m], s=2, alpha=0.35, color=CORES[c],
                  label=c, rasterized=True)
ax[1].set(xlabel="Inclinação (graus)", ylabel="Altitude média (km)", ylim=(150, 1700),
          title="Mapa orbital dos nós")
ax[1].legend(frameon=False, markerscale=5, loc="upper left")
fig.tight_layout(); fig.savefig(FIG / "01_populacao.png", dpi=160); plt.show()

# %%
graus = pd.Series(dict(G.degree()))
N, L = G.number_of_nodes(), G.number_of_edges()
k_med = 2 * L / N
comps = sorted(nx.connected_components(G), key=len, reverse=True)
GC = G.subgraph(comps[0])

rng = np.random.default_rng(SEMENTE)
fontes = rng.choice(list(GC.nodes), 300, replace=False)
dist = np.concatenate([list(nx.single_source_shortest_path_length(GC, s).values()) for s in fontes])
dist = dist[dist > 0]

# referência: grafo aleatório de Erdős–Rényi com os mesmos N e <k>
S = 0.5
for _ in range(200):
    S = 1 - np.exp(-k_med * S)

props = pd.Series({
    "Nós (N)": N, "Arestas (L)": L, "Densidade": nx.density(G), "Grau médio <k>": k_med,
    "Grau máximo": graus.max(), "Nós isolados (%)": 100 * (graus == 0).mean(),
    "Componentes conexas": len(comps),
    "Componente gigante (% dos nós)": 100 * len(comps[0]) / N,
    "  ... prevista por Erdős–Rényi (%)": 100 * S,
    "2ª maior componente (nós)": len(comps[1]),
    "Distância média na comp. gigante": dist.mean(),
    "  ... ln N / ln <k> (aleatória)": np.log(N) / np.log(k_med),
    "Diâmetro aproximado (maior distância amostrada)": dist.max(),
    "Clustering médio": nx.average_clustering(G),
    "Transitividade": nx.transitivity(G),
    "  ... esperado em Erdős–Rényi (<k>/N)": k_med / N,
    "Assortatividade de grau": nx.degree_assortativity_coefficient(G),
})
display(props.to_frame("valor").style.format("{:,.4f}"))

fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))

ks = np.arange(0, graus.max() + 1)
ccdf = np.array([(graus >= k).mean() for k in ks])
ax[0].loglog(ks[1:], ccdf[1:], "o", ms=4, color="#222", label="Rede orbital")
ax[0].loglog(ks[1:], stats.poisson.sf(ks[1:] - 1, k_med), "--", color="#999",
             label=f"Poisson (⟨k⟩ = {k_med:.2f})")
for c in ["Satélite ativo", "Detrito"]:
    g = graus[nos.index[nos.classe == c]]
    ax[0].loglog(ks[1:], [(g >= k).mean() for k in ks[1:]], "-", lw=1.5, color=CORES[c], label=c)
ax[0].set(xlabel="Grau k", ylabel="P(K ≥ k)", ylim=(2e-5, 1.5), title="Distribuição de grau (CCDF)")
ax[0].legend(frameon=False)

validos = conj[conj.v_rel >= V_MIN]
xs = np.logspace(-1.3, 1, 40)
ax[1].loglog(xs, [(validos.d_min < x).sum() for x in xs], "o", ms=4, color="#222", label="Pares observados")
ref = (validos.d_min < 10).sum() * (xs / 10) ** 2
ax[1].loglog(xs, ref, "--", color="#e4572e", label="∝ d²  (fluxo uniforme)")
ax[1].axvline(DELTA_D, color="#2a78d6", lw=1); ax[1].text(DELTA_D * 0.93, 3, "Δd", color="#2a78d6", ha="right")
ax[1].set(xlabel="Distância mínima d (km)", ylabel="Nº de pares com d_min < d",
          title="Conjunções acumuladas por distância")
ax[1].legend(frameon=False)

ax[2].hist(arestas.v_rel, bins=60, color="#2a78d6", alpha=0.85)
ax[2].axvline(arestas.v_rel.median(), color="#222", ls="--", lw=1)
ax[2].set(xlabel="Velocidade relativa no ponto de maior aproximação (km/s)", ylabel="Arestas",
          title="Velocidade relativa das conjunções")
fig.tight_layout(); fig.savefig(FIG / "02_propriedades.png", dpi=160); plt.show()

expo = np.polyfit(np.log(xs[xs >= 0.3]), np.log([(validos.d_min < x).sum() for x in xs[xs >= 0.3]]), 1)[0]
print(f"Expoente ajustado de N(<d) ~ d^a: a = {expo:.2f} (esperado: 2)")
print(f"Velocidade relativa mediana: {arestas.v_rel.median():.1f} km/s "
      f"| arestas acima de 10 km/s: {100 * (arestas.v_rel > 10).mean():.0f}%")
print(f"Variância/média do grau: {graus.var() / graus.mean():.2f} (Poisson = 1)")

# %%
idx = pd.Series(np.arange(N), index=nos.index)
vi, vj = idx[validos.norad_i].to_numpy(), idx[validos.norad_j].to_numpy()

def maior_componente(i, j, n=N):
    """Fração dos n nós na maior componente do grafo com arestas (i, j)."""
    A = sparse.coo_matrix((np.ones(len(i)), (i, j)), shape=(n, n))
    _, rot = connected_components(A, directed=False)
    return np.bincount(rot).max() / n

limiares = np.arange(0.25, 10.01, 0.25)
sens = []
for d in limiares:
    m = validos.d_min.to_numpy() < d
    k = 2 * m.sum() / N
    s = 0.5
    for _ in range(300):
        s = 1 - np.exp(-k * s)
    sens.append((d, k, maior_componente(vi[m], vj[m]), s if k > 1 else 0.0))
sens = pd.DataFrame(sens, columns=["delta_d", "k_medio", "S", "S_ER"])
d_critico = np.interp(1.0, sens.k_medio, sens.delta_d)

fig, ax = plt.subplots(1, 2, figsize=(12, 4))
ax[0].plot(sens.delta_d, sens.S, "o-", ms=3, color="#222", label="Rede orbital")
ax[0].plot(sens.delta_d, sens.S_ER, "--", color="#999", label="Erdős–Rényi com o mesmo ⟨k⟩")
ax[0].axvline(d_critico, color="#e4572e", lw=1, ls=":")
ax[0].text(d_critico + 0.15, 0.02, f"⟨k⟩ = 1 em Δd ≈ {d_critico:.1f} km", color="#e4572e")
ax[0].axvline(DELTA_D, color="#2a78d6", lw=1)
ax[0].set(xlabel="Limiar Δd (km)", ylabel="Fração dos nós na componente gigante (S)",
          title="Surgimento da componente gigante")
ax[0].legend(frameon=False, loc="center right")
ax[1].plot(sens.delta_d, sens.k_medio, "o-", ms=3, color="#222")
ax[1].plot(sens.delta_d, sens.k_medio.iloc[-1] * (sens.delta_d / 10) ** 2, "--", color="#e4572e", label="∝ Δd²")
ax[1].set(xlabel="Limiar Δd (km)", ylabel="Grau médio ⟨k⟩", title="Grau médio em função do limiar")
ax[1].legend(frameon=False)
fig.tight_layout(); fig.savefig(FIG / "03_limiar.png", dpi=160); plt.show()
display(sens[sens.delta_d.isin([1, 2, 3, 5, 7.5, 10])].set_index("delta_d"))

# %% [markdown]
# A maior parte da população catalogada é composta por satélites ativos e detritos. Os satélites ativos somam 59% dos nós, com mediana de altitude em 475 km devido às megaconstelações. Os detritos representam 33% do catálogo e têm mediana em 843 km, altitude em que o arrasto atmosférico é fraco demais para promover decaimento rápido. O mapa orbital destaca corredores preferenciais de inclinação em 53° para a Starlink, entre 97° e 99° nas órbitas heliossíncronas e entre 65° e 83° no legado soviético.
#
# Após a remoção de 192 pares co-orbitais, a rede resultante é esparsa, com 50.676 arestas e grau médio de 3,72. A componente gigante reúne 74% dos nós, enquanto 17% permanecem isolados. Um grafo de Erdős–Rényi equivalente teria 97% dos nós na componente gigante e distância média de 7,8. Já a rede orbital apresenta menor conectividade global, com distância média de 9,7 e diâmetro de pelo menos 50. Sua distribuição de graus é muito mais larga, com razão variância/média de 6,52 e grau máximo de 47. Ainda assim, a cauda sofre um corte acentuado perto do grau 40, afastando-se de uma lei de potência. O agrupamento médio é mínimo, de 0,003, o que condiz com cruzamentos rápidos entre planos distintos. A triagem física comporta-se conforme o esperado: o acumulado de pares escala como $N(<d) \propto d^{2,11}$, próximo ao comportamento quadrático de um fluxo uniforme. Além disso, os encontros são hipervelozes, com mediana de 12,2 km/s e 67% das arestas acima de 10 km/s.
#
# Ao variar o limiar $\Delta d$, o grau médio cresce quadraticamente e cruza $\langle k \rangle = 1$ perto de 3 km. Por causa da heterogeneidade espacial, a componente gigante surge antes do limiar aleatório, já com 6,7% dos nós em $\Delta d = 2$ km, e satura mais lentamente. A escolha de 5 km posiciona a rede acima da transição de percolação e longe da saturação, preservando o contraste entre regiões densas e rarefeitas.

# %% [markdown]
# ### 3.2 Centralidades e identificação do "paciente zero"

# %%
viz_ativos = {n: sum(G.nodes[v]["classe"] == "Satélite ativo" for v in G[n]) for n in G}
t = time.time()
cent = pd.DataFrame({
    "grau": graus,
    "forca": pd.Series(dict(G.degree(weight="weight"))),
    "pagerank": pd.Series(nx.pagerank(G, alpha=0.85, weight="weight")),
    "intermediacao": pd.Series(nx.betweenness_centrality(G, k=400, seed=SEMENTE)),
    "k_core": pd.Series(nx.core_number(G)),
    "ativos_vizinhos": pd.Series(viz_ativos),
})
print(f"Centralidades calculadas em {time.time() - t:.0f} s (intermediação aproximada com 400 pivôs)")
tab = nos.join(cent)

cols = ["nome", "classe", "pais", "altitude_km", "inclinacao_deg", "grau", "ativos_vizinhos",
        "forca", "pagerank", "intermediacao", "k_core"]
fmt = {"altitude_km": "{:.0f}", "inclinacao_deg": "{:.1f}", "forca": "{:.1f}",
       "pagerank": "{:.2e}", "intermediacao": "{:.4f}"}
print("Top 12 por PageRank ponderado (toda a rede):")
display(tab.sort_values("pagerank", ascending=False)[cols].head(12).style.format(fmt))

# %%
passivos = tab[tab.classe != "Satélite ativo"]
print("Candidatos a paciente zero: objetos SEM capacidade de manobra, por nº de satélites ativos vizinhos")
top_pz = passivos.sort_values(["ativos_vizinhos", "pagerank"], ascending=False)[cols].head(12)
display(top_pz.style.format(fmt))
PZ = top_pz.index[0]
print(f"Paciente zero escolhido: {nos.nome[PZ]} (NORAD {PZ})")

print("\nCorrelação de Spearman entre as centralidades:")
display(cent.corr(method="spearman").style.format("{:.2f}").background_gradient(cmap="Blues", vmin=0, vmax=1))

# %%
fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
for c in ["Detrito", "Corpo de foguete", "Satélite inativo", "Satélite ativo"]:
    m = tab.classe == c
    ax[0].scatter(tab.altitude_km[m], tab.grau[m] + rng.uniform(-.3, .3, m.sum()), s=3, alpha=0.3,
                  color=CORES[c], label=c, rasterized=True)
ax[0].scatter(tab.altitude_km[PZ], tab.grau[PZ], s=120, marker="*", color="k", zorder=5)
ax[0].annotate(nos.nome[PZ], (tab.altitude_km[PZ], tab.grau[PZ]), xytext=(12, 2), textcoords="offset points")
ax[0].set(xlabel="Altitude média (km)", ylabel="Grau", xlim=(250, 1600), title="Grau × altitude")
ax[0].legend(frameon=False, markerscale=4)

top1 = tab.sort_values("pagerank", ascending=False).head(int(0.01 * N))
comp_top = pd.DataFrame({"População": tab.classe.value_counts(normalize=True),
                         "Top 1%\nPageRank": top1.classe.value_counts(normalize=True),
                         "Top 1%\nintermediação": tab.sort_values("intermediacao", ascending=False)
                         .head(int(0.01 * N)).classe.value_counts(normalize=True)}).fillna(0).loc[CLASSES]
base = np.zeros(3)
for c in CLASSES:
    ax[1].bar(comp_top.columns, 100 * comp_top.loc[c], bottom=base, color=CORES[c], label=c)
    base += 100 * comp_top.loc[c].to_numpy()
ax[1].set(ylabel="% dos objetos", title="Quem são os hubs?"); ax[1].grid(False)

faixas = np.arange(250, 1601, 25)
tab["faixa"] = pd.cut(tab.altitude_km, faixas, labels=faixas[:-1])
porf = tab.groupby("faixa", observed=False).agg(n=("grau", "size"), k=("grau", "mean"))
ax[2].bar(faixas[:-1], porf.n, width=25, align="edge", color="#cfd6e4", label="Objetos na faixa")
ax2 = ax[2].twinx(); ax2.grid(False); ax2.spines["right"].set_visible(True)
ax2.plot(faixas[:-1] + 12.5, porf.k, color="#e4572e", lw=1.8)
ax2.set_ylabel("Grau médio na faixa", color="#e4572e")
ax[2].set(xlabel="Altitude média (km)", ylabel="Objetos por faixa de 25 km", yscale="log",
          title="Onde o risco se concentra")
fig.tight_layout(); fig.savefig(FIG / "04_centralidades.png", dpi=160); plt.show()

print("Grau médio por classe:"); display(tab.groupby("classe").grau.agg(["mean", "median", "max"]).loc[CLASSES])
faixa_pico = tab[(tab.altitude_km >= 450) & (tab.altitude_km < 500)]
print(f"Faixa 450–500 km: {len(faixa_pico):,} objetos ({100 * len(faixa_pico) / N:.0f}% dos nós), "
      f"grau médio {faixa_pico.grau.mean():.1f}; "
      f"{100 * arestas.norad_i.isin(faixa_pico.index).mul(arestas.norad_j.isin(faixa_pico.index)).mean():.0f}% das arestas ficam dentro dela")

# %%
# Vizinhança de 2 saltos do paciente zero (limitada aos vizinhos de maior risco)
ego1 = sorted(G[PZ], key=lambda v: -G[PZ][v]["weight"])
ego2 = {v for u in ego1 for v in sorted(G[u], key=lambda v: -G[u][v]["weight"])[:6]}
H = G.subgraph({PZ, *ego1, *ego2})
pos = nx.spring_layout(H, seed=SEMENTE, k=0.25, iterations=150, weight=None)
fig, ax = plt.subplots(figsize=(9.5, 7.5))
larg = np.array([H[u][v]["weight"] for u, v in H.edges])
nx.draw_networkx_edges(H, pos, ax=ax, width=0.4 + 1.8 * np.clip(larg / 2, 0, 1), edge_color="#9aa3b5", alpha=0.6)
for c in CLASSES:
    nn = [n for n in H if H.nodes[n]["classe"] == c and n != PZ]
    nx.draw_networkx_nodes(H, pos, nodelist=nn, node_size=[18 + 6 * H.degree(n) for n in nn],
                           node_color=CORES[c], label=c, ax=ax, linewidths=0.3, edgecolors="w")
nx.draw_networkx_nodes(H, pos, nodelist=[PZ], node_size=420, node_shape="*", node_color="k", ax=ax)
ax.annotate(nos.nome[PZ], pos[PZ], xytext=(10, 10), textcoords="offset points", weight="bold")
ax.legend(frameon=False, loc="lower left"); ax.axis("off")
ax.set_title(f"Vizinhança de {nos.nome[PZ]}: {H.number_of_nodes()} nós, {H.number_of_edges()} arestas (aresta mais grossa = mais perto)")
fig.tight_layout(); fig.savefig(FIG / "10_ego_paciente_zero.png", dpi=160); plt.show()

# %% [markdown]
# A faixa de 450 a 500 km concentra a principal região de risco topológico. Ela abriga 37% dos objetos e 69% das arestas, com grau médio de 7,0, quase o dobro da média global. No topo do PageRank predominam satélites ativos em órbitas heliossíncronas próximas a 97° que cruzam continuamente os planos da Starlink. O maior grau da rede pertence ao SHIYAN-6 01, com 47 conjunções.
#
# Entre os objetos passivos, incapazes de manobrar, o principal **paciente zero** é o **COSMOS 1862**, registro NORAD 18152. Trata-se de um satélite soviético inativo lançado em 1987, a 466 km de altitude e 82,5° de inclinação, cujos 39 vizinhos são todos satélites ativos. Os demais candidatos seguem perfil semelhante, reunindo outros satélites inativos, detritos da colisão Cosmos 2251/Iridium 33 e estágios de foguete que cruzam essa camada.
#
# As métricas evidenciam papéis estruturais distintos. Grau, força e *k-core* são fortemente correlacionados, com coeficientes de Spearman entre 0,88 e 0,94, enquanto PageRank e intermediação divergem. No top 1% por PageRank, 88% dos nós são satélites ativos. Já no top 1% por intermediação, os detritos alcançam 44%. Mesmo com grau menor, suas órbitas excêntricas atravessam várias altitudes e funcionam como pontes entre camadas.

# %% [markdown]
# ### 3.3 Comunidades orbitais

# %%
comunidades = nx.community.louvain_communities(G, weight="weight", seed=SEMENTE)
comunidades = sorted(comunidades, key=len, reverse=True)
Q = nx.community.modularity(G, comunidades, weight="weight")
rot_com = pd.Series({n: i for i, c in enumerate(comunidades) for n in c})
tab["comunidade"] = rot_com

# modelo nulo: mesma sequência de graus, ligações embaralhadas (modelo de configuração)
Gn = nx.Graph(nx.configuration_model(graus.loc[list(G.nodes)].tolist(), seed=SEMENTE))
Gn.remove_edges_from(nx.selfloop_edges(Gn))
Qn = nx.community.modularity(Gn, nx.community.louvain_communities(Gn, seed=SEMENTE))
Qsp = nx.community.modularity(G, nx.community.louvain_communities(G, weight=None, seed=SEMENTE), weight=None)

grandes = [c for c in comunidades if len(c) >= 30]
print(f"Louvain: {len(comunidades)} comunidades, das quais {len(grandes)} com ≥ 30 nós "
      f"(cobrem {100 * sum(map(len, grandes)) / N:.0f}% dos nós)")
print(f"Modularidade Q = {Q:.3f} (ponderada) | {Qsp:.3f} (sem pesos) | modelo nulo de configuração: {Qn:.3f}")

def eta2(valores, grupos):
    """Fração da variância de `valores` explicada pela partição `grupos` (razão de correlação)."""
    df = pd.DataFrame({"v": valores, "g": grupos}).dropna()
    entre = df.groupby("g").v.agg(["mean", "size"])
    return (entre["size"] * (entre["mean"] - df.v.mean()) ** 2).sum() / ((df.v - df.v.mean()) ** 2).sum()

em_gc = tab.index.isin(comps[0])
ang = np.deg2rad(nos.raan_deg)
print("Variância explicada pela comunidade (η², nós da componente gigante): "
      f"altitude = {eta2(tab.altitude_km[em_gc], tab.comunidade[em_gc]):.2f}, "
      f"inclinação = {eta2(tab.inclinacao_deg[em_gc], tab.comunidade[em_gc]):.2f}, "
      f"RAAN (cos) = {eta2(np.cos(ang)[em_gc], tab.comunidade[em_gc]):.2f}")

linhas = []
for i, c in enumerate(comunidades[:12]):
    t_ = tab.loc[list(c)]
    sub = G.subgraph(c)
    linhas.append({"comunidade": i, "nós": len(c),
                   "altitude mediana (km)": t_.altitude_km.median(),
                   "IQR altitude (km)": t_.altitude_km.quantile(.75) - t_.altitude_km.quantile(.25),
                   "inclinação modal (°)": t_.inclinacao_deg.round(0).mode().iloc[0],
                   "classe dominante": f"{t_.classe.mode().iloc[0]} ({100 * (t_.classe == t_.classe.mode().iloc[0]).mean():.0f}%)",
                   "% ativos": 100 * (t_.classe == "Satélite ativo").mean(),
                   "grau médio": t_.grau.mean(),
                   "arestas internas (%)": 100 * 2 * sub.number_of_edges() / max(t_.grau.sum(), 1)})
com_tab = pd.DataFrame(linhas).set_index("comunidade")
display(com_tab.style.format({"altitude mediana (km)": "{:.0f}", "IQR altitude (km)": "{:.0f}",
                              "inclinação modal (°)": "{:.0f}", "% ativos": "{:.0f}",
                              "grau médio": "{:.1f}", "arestas internas (%)": "{:.0f}"}))

# %%
fig, ax = plt.subplots(1, 2, figsize=(14, 4.8))
paleta = plt.cm.tab20(np.linspace(0, 1, 20))
outros = ~tab.comunidade.isin(range(12))
for a, (xcol, xlab) in zip(ax, [("inclinacao_deg", "Inclinação (graus)"), ("raan_deg", "RAAN — longitude do nó ascendente (graus)")]):
    xv = nos[xcol]
    a.scatter(xv[outros], tab.altitude_km[outros], s=1.5, color="#d0d0d0", rasterized=True)
    for i in range(12):
        m = tab.comunidade == i
        a.scatter(xv[m], tab.altitude_km[m], s=3, color=paleta[i], label=f"C{i} ({m.sum()})", rasterized=True)
    a.set(xlabel=xlab, ylabel="Altitude média (km)", ylim=(300, 1600))
ax[0].set_title("As 12 maiores comunidades no plano inclinação × altitude")
ax[1].set_title("... e no plano RAAN × altitude")
ax[1].legend(frameon=False, markerscale=4, ncol=2, fontsize=8, loc="upper right")
fig.tight_layout(); fig.savefig(FIG / "05_comunidades.png", dpi=160); plt.show()

# %% [markdown]
# O algoritmo de Louvain identificou estrutura modular genuína na rede ponderada, com modularidade $Q = 0{,}692$ contra $0{,}477$ no modelo nulo de configuração. As 43 comunidades com 30 nós ou mais cobrem 73% do catálogo. A partição é regida pela mecânica orbital: a comunidade explica 72% da variância de altitude e 37% da inclinação, mas apenas 1% da orientação do plano orbital, medida pelo RAAN. Logo, as comunidades correspondem a **cascas de altitude**.
#
# Emergem dois regimes opostos. O primeiro reúne **camadas de megaconstelações**, de C0 a C4, com 1.300 a 2.200 nós e 97% a 98% de satélites ativos. Essas camadas têm espessura de apenas 0 a 3 km em torno de 463 a 483 km, com grau médio próximo a 9 nas faixas de 53° e cerca de 5 nas de 43°. O segundo regime corresponde a **nuvens de detritos**, nas comunidades C5, C7 e C9 a C11, com cerca de 70% a 80% de detritos espaciais. Elas formam cascas espessas entre 770 e 860 km, com intervalo interquartil de 110 a 200 km, inclinação próxima a 99° e grau médio de 2,6 a 2,8. Essas nuvens associam-se sobretudo ao teste do Fengyun-1C e a estágios de foguete.

# %% [markdown]
# ### 3.4 Robustez e percolação

# %%
nos_lista = np.array(list(G.nodes))
ei, ej = idx[arestas.norad_i].to_numpy(), idx[arestas.norad_j].to_numpy()

def curva_remocao(ordem, fracoes):
    """S (fração dos N nós originais na maior componente) após remover os primeiros f·N nós de `ordem`."""
    pos = np.empty(N, dtype=int); pos[idx[ordem].to_numpy()] = np.arange(N)
    out = []
    for f in fracoes:
        vivo = pos >= int(f * N)
        m = vivo[ei] & vivo[ej]
        out.append(maior_componente(ei[m], ej[m]))
    return np.array(out)

fracoes = np.linspace(0, 0.5, 51)
estrategias = {
    "Aleatória (média de 10)": None,
    "Maior grau": cent.grau.sort_values(ascending=False).index,
    "Maior PageRank": cent.pagerank.sort_values(ascending=False).index,
    "Maior intermediação": cent.intermediacao.sort_values(ascending=False).index,
}
curvas = {}
for nome, ordem in estrategias.items():
    if ordem is None:
        curvas[nome] = np.mean([curva_remocao(pd.Index(rng.permutation(nos_lista)), fracoes) for _ in range(10)], axis=0)
    else:
        curvas[nome] = curva_remocao(ordem, fracoes)
# cenário realista: só os objetos passivos (lixo) são removidos - "remoção ativa de detritos"
ordem_adr = passivos.sort_values("grau", ascending=False).index.append(tab.index[tab.classe == "Satélite ativo"])
curvas["Maior grau, só objetos passivos"] = np.where(fracoes <= len(passivos) / N, curva_remocao(ordem_adr, fracoes), np.nan)

fig, ax = plt.subplots(figsize=(7.5, 4.5))
estilos = ["--", "-", "-", "-", ":"]; cores = ["#888", "#e4572e", "#2a78d6", "#3a9d5d", "#222"]
for (nome, s), ls, c in zip(curvas.items(), estilos, cores):
    ax.plot(100 * fracoes, s, ls, color=c, lw=1.8, label=nome)
ax.set(xlabel="Nós removidos (% de N)", ylabel="Fração dos nós na componente gigante (S)",
       title="Robustez da rede de conjunções")
ax.legend(frameon=False)
fig.tight_layout(); fig.savefig(FIG / "06_robustez.png", dpi=160); plt.show()

def f_critico(s, corte=0.01):
    abaixo = np.flatnonzero(np.nan_to_num(s, nan=1.0) < corte)
    return 100 * fracoes[abaixo[0]] if len(abaixo) else np.nan
display(pd.DataFrame({"S após remover 5%": {k: v[5] for k, v in curvas.items()},
                      "S após remover 10%": {k: v[10] for k, v in curvas.items()},
                      "f crítico (S < 1%) em % de N": {k: f_critico(v) for k, v in curvas.items()}}))
k2 = (graus ** 2).mean()
print(f"Critério de Molloy–Reed: <k²>/<k> = {k2 / k_med:.2f}  ->  f_c aleatório teórico = {100 * (1 - 1 / (k2 / k_med - 1)):.0f}%")

# %% [markdown]
# A análise de robustez mostra que a rede resiste bem a falhas aleatórias. A componente gigante persiste mesmo após a remoção de metade dos nós, em concordância com o limiar teórico de 89% previsto pelo critério de Molloy–Reed. Sob ataque dirigido, a fragmentação ocorre mais cedo, mas ainda exige remover uma parcela elevada da rede: 27% dos nós por grau, 40% por PageRank e 42% por intermediação. Isso confirma a ausência da fragilidade extrema típica de redes livres de escala, pois os hubs formam camadas densas inteiras em vez de poucos nós isolados.
#
# No cenário realista de remoção ativa restrita a objetos passivos, retirar os passivos mais conectados, correspondentes a cerca de 7% de $N$, derruba a componente gigante rapidamente para 0,44 ao eliminar pontes entre camadas. Contudo, a curva estabiliza em 0,38 mesmo após a remoção de todos os objetos passivos catalogados. A camada de satélites ativos sustenta sua própria componente conectada.

# %% [markdown]
# ### 3.5 Fragmentação e cascata de Kessler

# %%
sats = satrecs_do_catalogo(nos.reset_index(drop=True))
JD0 = jd_ref()
pos_no = pd.Series(np.arange(N), index=nos.index)         # norad -> índice em `sats`
norad_de = nos.index.to_numpy()

def com_cache(nome, func):
    """Executa `func` uma única vez e guarda o resultado em data/processed (simulações são lentas)."""
    arq = PROC / nome
    if arq.exists():
        return pd.read_csv(arq)
    df = func(); df.to_csv(arq, index=False); return df

# --- Experimento A: 40 objetos passivos de graus variados, 50 fragmentos cada ---------------
K_A, N_PAIS = 50, 40
rngA = np.random.default_rng(SEMENTE)
estratos = pd.qcut(passivos.grau.rank(method="first"), 8, labels=False)
pais_A = np.concatenate([rngA.choice(passivos.index[estratos == q], N_PAIS // 8, replace=False) for q in range(8)])
pais_A[-5:] = passivos.sort_values("grau", ascending=False).index[:5]     # garante os maiores hubs

def exp_A():
    r = np.random.default_rng(SEMENTE)
    frags, dono = [], []
    for p in pais_A:
        f = fragmentar(sats[pos_no[p]], JD0, K_A, r)
        frags += f; dono += [p] * len(f)
    c = conjuncoes_dos_fragmentos(sats, frags, JD0, JANELA_H, DELTA_D)
    c["pai"] = np.array(dono)[c.frag]
    c["alvo"] = norad_de[c.alvo]
    return c[c.alvo != c.pai]

cA = com_cache("frag_expA.csv", exp_A)
cA = cA[cA.v_rel >= V_MIN]
cA["alvo_ativo"] = (nos.classe.loc[cA.alvo] == "Satélite ativo").to_numpy()
resA = pd.DataFrame({"grau_pai": graus.loc[pais_A].to_numpy(),
                     "altitude_km": nos.altitude_km.loc[pais_A].to_numpy()}, index=pais_A)
resA["conjuncoes_frag"] = cA.groupby("pai").size().reindex(pais_A).fillna(0)
resA["objetos_alcancados"] = cA.groupby("pai").alvo.nunique().reindex(pais_A).fillna(0)
resA["ativos_alcancados"] = cA[cA.alvo_ativo].groupby("pai").alvo.nunique().reindex(pais_A).fillna(0)
resA["por_fragmento"] = resA.conjuncoes_frag / K_A
rho, pval = stats.spearmanr(resA.grau_pai, resA.objetos_alcancados)
rho_a, pval_a = stats.spearmanr(passivos.ativos_vizinhos.loc[pais_A], resA.ativos_alcancados)

# --- Experimento B: o paciente zero em detalhe, 200 fragmentos -------------------------------
K_B = 200
def exp_B():
    frags = fragmentar(sats[pos_no[PZ]], JD0, K_B, np.random.default_rng(SEMENTE + 1))
    c = conjuncoes_dos_fragmentos(sats, frags, JD0, JANELA_H, DELTA_D)
    c["alvo"] = norad_de[c.alvo]
    return c[c.alvo != PZ]

cB = com_cache("frag_expB.csv", exp_B)
cB = cB[cB.v_rel >= V_MIN]
cB["alvo_ativo"] = (nos.classe.loc[cB.alvo] == "Satélite ativo").to_numpy()
linhas = []
for k in [10, 25, 50, 100, 200]:
    c = cB[cB.frag < k]
    # rede depois da ruptura: sai o nó destruído, entram k fragmentos e suas arestas
    m = (ei != pos_no[PZ]) & (ej != pos_no[PZ])
    fi = N + c.frag.to_numpy(); fj = pos_no[c.alvo].to_numpy()
    S_dep = maior_componente(np.r_[ei[m], fi], np.r_[ej[m], fj], n=N + k) * (N + k) / N
    linhas.append({"k fragmentos": k, "conjunções": len(c), "objetos alcançados": c.alvo.nunique(),
                   "ativos alcançados": c[c.alvo_ativo].alvo.nunique(),
                   "fragmentos com ≥1 conjunção (%)": 100 * c.frag.nunique() / k,
                   "ΔL na rede (%)": 100 * (len(c) - graus[PZ]) / L,
                   "nós na comp. gigante (antes → depois)": f"{len(comps[0]):,} → {round(S_dep * N):,}"})
resB = pd.DataFrame(linhas).set_index("k fragmentos")

fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
sc = ax[0].scatter(resA.grau_pai, resA.objetos_alcancados, c=resA.altitude_km, cmap="viridis", s=40, edgecolor="k", lw=0.3)
plt.colorbar(sc, ax=ax[0], label="Altitude do objeto-pai (km)")
ax[0].set(xlabel="Grau do objeto antes da ruptura", ylabel=f"Objetos a < {DELTA_D:.0f} km de algum dos {K_A} fragmentos",
          title=f"O grau prevê o alcance da nuvem (ρ = {rho:.2f})")
ax[1].plot(resB.index, resB["objetos alcançados"], "o-", color="#222", label="Objetos alcançados")
ax[1].plot(resB.index, resB["ativos alcançados"], "o-", color=CORES["Satélite ativo"], label="... dos quais satélites ativos")
ax[1].axhline(graus[PZ], color="#e4572e", ls="--", lw=1); ax[1].text(200, graus[PZ] + 3, "grau original do nó", color="#e4572e", ha="right")
ax[1].set(xlabel="Nº de fragmentos k", ylabel="Objetos", title=f"Ruptura de {nos.nome[PZ]}")
ax[1].legend(frameon=False)
alt_alvos = nos.altitude_km.loc[cB.alvo]
ax[2].hist(alt_alvos, bins=np.arange(250, 1001, 12.5), color="#e0a100")
ax[2].axvline(nos.altitude_km[PZ], color="k", ls="--", lw=1)
ax[2].set(xlabel="Altitude dos objetos alcançados (km)", ylabel="Conjunções em 24 h",
          title="A nuvem contamina faixas vizinhas")
fig.tight_layout(); fig.savefig(FIG / "07_fragmentacao.png", dpi=160); plt.show()

print(f"Experimento A ({N_PAIS} objetos × {K_A} fragmentos): Spearman(grau, objetos alcançados) = {rho:.2f} (p = {pval:.1e}); "
      f"Spearman(ativos vizinhos, ativos alcançados) = {rho_a:.2f} (p = {pval_a:.1e})")
print(f"  conjunções por fragmento: mediana {resA.por_fragmento.median():.2f}, máx {resA.por_fragmento.max():.2f}; "
      f"grau médio dos nós passivos: {passivos.grau.mean():.2f}")
print(f"\nExperimento B — {nos.nome[PZ]} (grau {graus[PZ]}, {cent.ativos_vizinhos[PZ]} ativos vizinhos):")
display(resB.style.format({"fragmentos com ≥1 conjunção (%)": "{:.0f}", "ΔL na rede (%)": "{:+.2f}"}))
print(f"Faixa de altitude dos objetos alcançados (5%–95%): {alt_alvos.quantile(.05):.0f}–{alt_alvos.quantile(.95):.0f} km "
      f"(pai a {nos.altitude_km[PZ]:.0f} km)")

# %%
K_C, GERACOES = 100, 4
D_HITS = [0.1, 0.2, 0.5, 1.0]

def exp_C():
    partes = []
    for d in D_HITS:
        r = cascata(sats, int(pos_no[PZ]), JD0, K_C, d, GERACOES, np.random.default_rng(SEMENTE), max_frag=9000)
        r.insert(0, "d_hit", d); partes.append(r)
    return pd.concat(partes, ignore_index=True)

casc = com_cache("cascata_expC.csv", exp_C)
casc["R"] = casc.atingidos / casc.rupturas_ativas          # nº de reprodução da geração
casc["hits_por_frag"] = casc.atingidos / casc.fragmentos

# taxa de impactos de 1ª geração em função de d_hit, a partir do experimento B (200 fragmentos)
hv = cB[cB.v_rel >= 1.0]
ds = np.logspace(np.log10(0.3), np.log10(5), 30)
hits = np.array([(hv.d_min < d).sum() for d in ds]) / K_B                  # conjunções por fragmento, por dia
A_fit = np.sum(hits * ds ** 2) / np.sum(ds ** 4)                           # hits ≈ A · d²
d_crit = lambda k: 1 / np.sqrt(A_fit * k)

fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
ax[0].loglog(ds, hits, "o", ms=4, color="#222", label="Simulação (1ª geração)")
ax[0].loglog(ds, A_fit * ds ** 2, "--", color="#e4572e", label=f"A·d², A = {A_fit:.4f} km⁻²·dia⁻¹")
ax[0].set(xlabel="Raio de impacto d_hit (km)", ylabel="Impactos por fragmento por dia",
          title="Taxa de impactos × raio de impacto")
ax[0].set_xticks([0.3, 0.5, 1, 2, 5], ["0,3", "0,5", "1", "2", "5"]); ax[0].minorticks_off()
ax[0].legend(frameon=False)
kk = np.logspace(1, 3.5, 50)
ax[1].loglog(kk, d_crit(kk), color="#222")
ax[1].fill_between(kk, d_crit(kk), 10, color="#e4572e", alpha=0.15); ax[1].fill_between(kk, 0.01, d_crit(kk), color="#2a78d6", alpha=0.12)
ax[1].text(300, 1.5, "supercrítico (R > 1)\ncascata cresce", color="#b23c1d", ha="center")
ax[1].text(40, 0.06, "subcrítico (R < 1)\ncascata se extingue", color="#1f5aa3", ha="center")
ax[1].set(xlabel="Fragmentos por ruptura (k)", ylabel="Raio de impacto crítico (km), janela de 1 dia", ylim=(0.02, 6),
          title="Fronteira crítica R = k·A·d² = 1")
for d, c in zip(D_HITS, ["#2a78d6", "#3a9d5d", "#e0a100", "#e4572e"]):
    s = casc[casc.d_hit == d]
    ax[2].plot(np.r_[0, s.geracao], np.r_[1, s.destruidos_acum], "o-", color=c,
               label=f"d_hit = {d} km (R₁ = {s.R.iloc[0]:.1f})")
ax[2].set(xlabel="Geração (dias após a ruptura inicial)", ylabel="Objetos destruídos (acumulado)", yscale="log",
          title=f"Cascata a partir de {nos.nome[PZ]} (k = {K_C})")
ax[2].legend(frameon=False, loc="lower right")
fig.tight_layout(); fig.savefig(FIG / "08_cascata.png", dpi=160); plt.show()

display(casc.style.format({"R": "{:.2f}", "hits_por_frag": "{:.4f}", "d_hit": "{:.1f}"}))
print(f"Raio de impacto crítico para k = {K_C} e janela de 1 dia: {d_crit(K_C) * 1000:.0f} m")

# extrapolação para seções de choque físicas: hits = A · d² · T  (por fragmento)
print("\nExtrapolação para raios de colisão reais (apenas objetos catalogados como alvos):")
for raio_m in [1, 5, 10]:
    por_ano = A_fit * (raio_m / 1000) ** 2 * 365
    print(f"  raio combinado de {raio_m:>2} m: {por_ano:.1e} colisões por fragmento por ano "
          f"-> {por_ano * 1000:.2f} colisões secundárias por ano para uma nuvem de 1000 fragmentos")
for k in [100, 1000]:
    print(f"  tempo até R = 1 com raio de 5 m e k = {k}: {1 / (k * A_fit * 0.005 ** 2):,.0f} dias")

# %% [markdown]
# No Experimento A, simulamos 40 objetos passivos com 50 fragmentos cada. O grau pré-ruptura correlacionou-se fortemente com o número de objetos alcançados pela nuvem, atingindo Spearman $\rho = 0{,}72$. Esse resultado valida o uso do grau na rede intacta para identificar candidatos a paciente zero. No Experimento B, a ruptura do COSMOS 1862 amplia seu alcance de 39 vizinhos para 525 objetos com 50 fragmentos e **1.579 objetos** com 200 fragmentos. Desse total, 1.457 são satélites ativos, cerca de 9% da frota operacional. A nuvem espalha conjunções por mais de 100 km de altitude, entre 460 e 572 km. Ainda assim, uma ruptura isolada altera pouco a topologia global, acrescentando 5% de arestas e elevando a componente gigante de 20.132 para 20.572 nós.
#
# Na simulação multigeracional do Experimento C, a taxa de impactos por fragmento segue a dependência quadrática esperada do raio de impacto, com taxa ajustada $A \approx 0{,}52\text{ km}^{-2}\cdot\text{dia}^{-1}$. Modelando o processo de ramificação pelo número de reprodução $R = k A d_{\text{hit}}^2 T$, obtém-se um **raio crítico de aproximadamente 139 m** para $k = 100$ fragmentos por ruptura em uma janela de um dia. A simulação reproduz essa transição de limiar. Com raio de 100 m, a cascata se extingue após destruir 5 objetos. Acima do limiar, ela cresce exponencialmente, atingindo 33 objetos em quatro dias para 200 m, 643 em três dias para 500 m e 1.267 em dois dias para 1 km. Ao extrapolar $R$ para um raio físico combinado de 5 m, sem manobras evasivas, uma nuvem de 1.000 fragmentos geraria cerca de 4,7 colisões secundárias por ano. Nessa escala física, o tempo para alcançar $R = 1$ passa a meses ou anos, chegando a cerca de 2 anos para 100 fragmentos e 77 dias para 1.000 fragmentos.

# %% [markdown]
# ### 3.6 Assortatividade e segregação de risco

# %%
def assort_categ(rot_i, rot_j):
    """Coeficiente de assortatividade de Newman para um atributo categórico (arestas não-direcionadas)."""
    cats, inv = np.unique(np.r_[rot_i, rot_j], return_inverse=True)
    a, b = inv[:len(rot_i)], inv[len(rot_i):]
    M = np.zeros((len(cats), len(cats)))
    np.add.at(M, (a, b), 1); np.add.at(M, (b, a), 1)
    e = M / M.sum(); q = e.sum(1)
    return (np.trace(e) - q @ q) / (1 - q @ q), pd.DataFrame(e, index=cats, columns=cats)

def assort_num(x_i, x_j):
    return np.corrcoef(np.r_[x_i, x_j], np.r_[x_j, x_i])[0, 1]

ai, aj = arestas.norad_i.to_numpy(), arestas.norad_j.to_numpy()
tab["faixa_100km"] = (tab.altitude_km // 100 * 100).astype(int)
linhas = []
rngp = np.random.default_rng(SEMENTE)
for nome, col in [("Classe do objeto", "classe"), ("Status (ativo/inativo)", "status"),
                  ("País / organização", "pais"), ("Constelação (só payloads)", "constelacao"),
                  ("Tamanho (RCS)", "tamanho"), ("Faixa de altitude (100 km)", "faixa_100km")]:
    s = tab[col] if col in tab else nos[col]
    r, _ = assort_categ(s.loc[ai].to_numpy(), s.loc[aj].to_numpy())
    # nulo: rótulos permutados entre os nós (mantém a topologia)
    nulos = []
    for _ in range(30):
        sp = pd.Series(rngp.permutation(s.to_numpy()), index=s.index)
        nulos.append(assort_categ(sp.loc[ai].to_numpy(), sp.loc[aj].to_numpy())[0])
    linhas.append({"atributo": nome, "r": r, "nulo (média)": np.mean(nulos), "z": (r - np.mean(nulos)) / np.std(nulos)})
for nome, s in [("Grau", graus), ("Altitude média", nos.altitude_km), ("Inclinação", nos.inclinacao_deg),
                ("Ano de lançamento", nos.ano_lancamento)]:
    ok = s.loc[ai].notna().to_numpy() & s.loc[aj].notna().to_numpy()
    linhas.append({"atributo": nome + " (numérico)", "r": assort_num(s.loc[ai[ok]].to_numpy(), s.loc[aj[ok]].to_numpy()),
                   "nulo (média)": np.nan, "z": np.nan})
display(pd.DataFrame(linhas).set_index("atributo").style.format({"r": "{:+.3f}", "nulo (média)": "{:+.4f}", "z": "{:.0f}"}, na_rep="—"))

# %%
# Matrizes de mistura: razão observado / esperado se as arestas ligassem "pontas" ao acaso
def razao_mistura(col, ordem):
    _, e = assort_categ(tab[col].loc[ai].to_numpy(), tab[col].loc[aj].to_numpy())
    e = e.loc[ordem, ordem]; q = e.sum(1)
    return e / np.outer(q, q) * e.values.sum(), e

fig, ax = plt.subplots(1, 3, figsize=(17, 4.6), gridspec_kw={"width_ratios": [1, 1, 1.25]})
raz, e_cl = razao_mistura("classe", CLASSES)
im = ax[0].imshow(np.log2(raz), cmap="RdBu_r", vmin=-2, vmax=2)
ax[0].set_xticks(range(4), CLASSES, rotation=25, ha="right"); ax[0].set_yticks(range(4), CLASSES)
for i in range(4):
    for j in range(4):
        ax[0].text(j, i, f"{raz.iloc[i, j]:.2f}", ha="center", va="center", fontsize=10)
ax[0].set_title("Mistura por classe (observado / esperado)"); ax[0].grid(False)

paises = tab.pais.loc[np.r_[ai, aj]].value_counts().index[:6].tolist()
tab["pais6"] = tab.pais.where(tab.pais.isin(paises), "Outros")
razp, _ = razao_mistura("pais6", paises + ["Outros"])
ax[1].imshow(np.log2(razp), cmap="RdBu_r", vmin=-2, vmax=2)
ax[1].set_xticks(range(7), razp.columns, rotation=25, ha="right"); ax[1].set_yticks(range(7), razp.index)
for i in range(7):
    for j in range(7):
        ax[1].text(j, i, f"{razp.iloc[i, j]:.2f}", ha="center", va="center", fontsize=9)
ax[1].set_title("Mistura por país (observado / esperado)"); ax[1].grid(False)

# exposição: conjunções de cada constelação ativa com lixo de cada evento/origem, por 1000 satélites
ar = arestas.assign(ci=tab.classe.loc[ai].to_numpy(), cj=tab.classe.loc[aj].to_numpy())
a1 = ar[(ar.ci == "Satélite ativo") & (ar.cj.isin(["Detrito", "Corpo de foguete"]))].rename(columns={"norad_i": "sat", "norad_j": "lixo"})
a2 = ar[(ar.cj == "Satélite ativo") & (ar.ci.isin(["Detrito", "Corpo de foguete"]))].rename(columns={"norad_j": "sat", "norad_i": "lixo"})
expo_df = pd.concat([a1, a2])[["sat", "lixo", "d_min"]]
expo_df["constelacao"] = nos.constelacao.loc[expo_df.sat].to_numpy()
expo_df["origem"] = nos.origem.loc[expo_df.lixo].to_numpy()
top_or = expo_df.origem.value_counts().index[:8]
top_co = [c for c in nos.constelacao[nos.classe == "Satélite ativo"].value_counts().index if c != "—"][:8]
mat = pd.crosstab(expo_df.constelacao, expo_df.origem).reindex(index=top_co, columns=top_or).fillna(0)
n_sat = nos[nos.classe == "Satélite ativo"].constelacao.value_counts().reindex(top_co)
mat1000 = mat.div(n_sat, axis=0) * 1000
ax[2].imshow(mat1000, cmap="YlOrRd", aspect="auto")
ax[2].set_xticks(range(len(top_or)), top_or, rotation=30, ha="right")
ax[2].set_yticks(range(len(top_co)), [f"{c} (n={n_sat[c]:,})" for c in top_co])
for i in range(len(top_co)):
    for j in range(len(top_or)):
        ax[2].text(j, i, f"{mat1000.iloc[i, j]:.0f}", ha="center", va="center", fontsize=9,
                   color="w" if mat1000.iloc[i, j] > 0.6 * mat1000.values.max() else "k")
ax[2].set_title("Conjunções com lixo por 1000 satélites, por origem"); ax[2].grid(False)
fig.tight_layout(); fig.savefig(FIG / "09_assortatividade.png", dpi=160); plt.show()

print("Fração das arestas por par de classes (%):"); display((100 * e_cl).style.format("{:.1f}"))
frac_lixo = expo_df.groupby("constelacao").size().reindex(top_co) / n_sat * 1000
print("Conjunções com lixo (detritos + corpos de foguete) por 1000 satélites ativos:")
display(frac_lixo.to_frame("por 1000 satélites").T.style.format("{:.0f}"))
ss = ar[(tab.constelacao.loc[ai].to_numpy() == "Starlink") & (tab.constelacao.loc[aj].to_numpy() == "Starlink")]
print(f"Arestas Starlink–Starlink: {len(ss):,} ({100 * len(ss) / L:.0f}% de todas); "
      f"arestas com pelo menos um Starlink: {100 * ((tab.constelacao.loc[ai].to_numpy() == 'Starlink') | (tab.constelacao.loc[aj].to_numpy() == 'Starlink')).mean():.0f}%")
print(f"Eventos de fragmentação: participação nas conjunções lixo–ativo: " +
      ", ".join(f"{o} {100 * v:.0f}%" for o, v in expo_df.origem.value_counts(normalize=True).head(4).items()))

# %% [markdown]
# Todos os atributos categóricos exibem assortatividade positiva estatisticamente significativa, com escores $z$ superiores a 90. Os valores mais altos ocorrem para faixa de altitude, com 0,75, e status operacional, com 0,68, enquanto país apresenta o menor valor, de 0,24. Como variável contínua, a altitude atinge 0,96 e induz a segregação dos demais atributos. Há duas exceções relevantes: o grau é neutro, com 0,002, e a inclinação é disassortativa, com $-0{,}18$, pois as conjunções ocorrem no cruzamento entre planos distintos.
#
# Consequentemente, satélites ativos encontram sobretudo outros satélites ativos, somando 71% das arestas, dos quais 52% são pares Starlink–Starlink. Detritos encontram detritos em 13% das arestas, valor 3,6 vezes superior ao esperado ao acaso. Restam apenas 8% para pares ativo–detrito, valor correspondente à soma das duas entradas simétricas da matriz e próximo de um quarto do esperado. Apesar dessa segregação, a exposição ao lixo espacial, somando detritos e corpos de foguete por 1.000 satélites, varia cerca de sete vezes entre as principais constelações. Planet e Starlink registram 145 e 156 conjunções diárias por operar abaixo das nuvens principais, contra 801 na Kuiper e 1.022 na Qianfan. O teste antissatélite do **Fengyun-1C**, com 15%, e estágios do **CZ-6A**, com 14%, lideram as conjunções lixo–ativo. Já a OneWeb, a 1.200 km, enfrenta sobretudo estágios legados SL-14 e Delta 1.

# %% [markdown]
# ### 3.7 Discussão integrada
#
# Em conjunto, as descobertas indicam que o risco orbital é estrutural e organizado em camadas, não concentrado em objetos isolados. Embora os detritos apresentem grau médio mais baixo, suas órbitas excêntricas conectam cascas distintas. Assim, a remoção ativa de lixo atua principalmente no isolamento entre camadas e ajuda a limitar cascatas, enquanto o congestionamento nas megaconstelações exige coordenação e manobras entre operadores. Por fim, a topologia de 24 horas aponta a altitude em que uma cascata iniciaria mais rápido, na camada de 465 km. O risco duradouro, porém, depende do tempo de residência orbital. A 465 km, o arrasto limpa fragmentos em poucos anos e os satélites ativos manobram. Entre 750 e 900 km, por outro lado, os detritos permanecem em órbita por séculos sem capacidade de manobra.

# %% [markdown]
# ## 4. Limitações e Conclusão
#
# ### 4.1 Limitações
#
# O presente estudo possui quatro limitações principais:
#
# 1. **Precisão e janela temporal:** os TLEs apresentam erro posicional da ordem de 1 km e a análise cobre apenas um dia, de 14 a 15/11/2026. Por isso, as arestas medem compartilhamento de espaço, não probabilidade calibrada de colisão.
# 2. **Manobras evasivas:** desvios operacionais de satélites ativos não constam nos dados, o que superestima o risco real em pares entre satélites ativos.
# 3. **Cobertura do catálogo:** apenas objetos rastreados acima de 10 cm com TLE público foram incluídos, ficando de fora detritos subcatalogados entre 1 e 10 cm e objetos sem efemérides públicas.
# 4. **Simplificação física:** o modelo de fragmentação desconsidera massa, área e arrasto atmosférico, e a extrapolação para raios métricos pressupõe validade contínua da lei quadrática $\propto d^2$.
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

# %% [markdown]
# ## Apêndice: Exportação de artefatos
#
# A célula final exporta a rede enriquecida com métricas para o Gephi em `data/processed/rede_lixo_espacial.gexf`, a tabela de atributos dos nós em `data/processed/nos_metricas.csv` e a visualização interativa da vizinhança do paciente zero em `figures/rede_paciente_zero.html`.

# %%
# Exportação: rede completa para o Gephi (GEXF) e vizinhança interativa (pyvis)
Gx = G.copy()
for col in ["grau", "pagerank", "intermediacao", "k_core", "ativos_vizinhos", "comunidade"]:
    nx.set_node_attributes(Gx, tab[col].astype(float).to_dict(), col)
nx.write_gexf(Gx, PROC / "rede_lixo_espacial.gexf")
tab.drop(columns=["faixa", "pais6", "norad"]).to_csv(PROC / "nos_metricas.csv")

from pyvis.network import Network
net = Network(height="780px", width="100%", bgcolor="#0b1026", font_color="#e8e8f0", cdn_resources="in_line")
for n in H:
    d = H.nodes[n]
    net.add_node(int(n), label=d["nome"] if H.degree(n) > 8 or n == PZ else " ", color=CORES[d["classe"]] if n != PZ else "#ffffff",
                 size=6 + 1.2 * G.degree(n), title=f"{d['nome']} | {d['classe']} | {d['pais']} | {d['altitude_km']:.0f} km | grau {G.degree(n)}")
for u, v, d in H.edges(data=True):
    net.add_edge(int(u), int(v), value=float(d["weight"]), title=f"d_min = {d['d_min']:.2f} km, v_rel = {d['v_rel']:.1f} km/s")
net.barnes_hut(gravity=-4000, spring_length=90)
Path(FIG / "rede_paciente_zero.html").write_text(net.generate_html(), encoding="utf-8")
print("Arquivos gerados: data/processed/rede_lixo_espacial.gexf, data/processed/nos_metricas.csv, figures/rede_paciente_zero.html")
