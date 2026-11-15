# Fonte do notebook relatorio.ipynb (formato "percent"). Gerar com: python src/gerar_notebook.py

# %% [markdown]
# # A Teia do Lixo Espacial
# ## Risco de colisão orbital e a Síndrome de Kessler na órbita baixa da Terra
#
# **Ciência das Redes — Projeto Final** · UTFPR, Campus Curitiba · Prof. Ricardo Lüders
#
# **Gabriel Paludeto · Julia Romanetto dos Santos**
#
# > **Uso de inteligência artificial.** Utilizamos inteligência artificial (modelo Claude Fable 5.2, da Anthropic) como auxílio na geração do código e da metodologia deste trabalho.

# %% [markdown]
# ## 1. Introdução
#
# A órbita baixa da Terra (LEO, abaixo de 2000 km) concentra a maior parte dos satélites em operação e também a maior parte do lixo espacial: satélites mortos, estágios de foguete e fragmentos de explosões e colisões, todos a mais de 27 000 km/h. Em 1978, Donald Kessler mostrou que, acima de uma densidade crítica, cada colisão produz fragmentos suficientes para causar novas colisões, numa reação em cadeia — a **Síndrome de Kessler**.
#
# Este trabalho trata o problema como uma **rede**: os nós são os objetos catalogados e as arestas ligam pares que passam perigosamente perto um do outro. Com ela respondemos a quatro perguntas:
#
# 1. **Paciente zero** — quais objetos são hubs de risco, cuja destruição atingiria mais satélites?
# 2. **Comunidades orbitais** — o risco é homogêneo ou se concentra em faixas de altitude e inclinação?
# 3. **Cascata de Kessler** — o que acontece com a rede quando um hub é destruído e vira *k* fragmentos? Existe um ponto crítico?
# 4. **Assortatividade** — o risco se concentra por tipo de objeto, país ou constelação?

# %% [markdown]
# ## 2. Dados e construção da rede
#
# **Rede.** Grafo não-direcionado e ponderado $G=(V,E)$. Cada nó é um objeto catalogado em LEO. Existe aresta entre $i$ e $j$ se a distância mínima entre eles, numa janela de 24 h, for menor que $\Delta d = 5$ km; o peso é o risco de conjunção $w_{ij} = 1/d_{\min}$.
#
# **Coleta.** Elementos orbitais (formato GP/TLE) e o catálogo SATCAT, ambos do **CelesTrak**, baixados em 14/11/2026. O grupo `active` traz os satélites ativos; corpos de foguete, detritos e satélites inativos foram obtidos por consultas por nome (`R/B`, `DEB`, `COSMOS`, ...). Não usamos o Space-Track (exige cadastro), então ficaram de fora os objetos sem TLE público — principalmente satélites militares dos EUA. Mantivemos objetos com apogeu abaixo de 2000 km, TLE com no máximo 10 dias de idade e registro no SATCAT: **27 216 objetos**, em vez da amostra de ~500 prevista na proposta. Usar o catálogo inteiro evita que a amostragem distorça as densidades, que são justamente o que se quer medir.
#
# **Atributos dos nós.** Tipo (payload, corpo de foguete, detrito), status operacional, país/organização, constelação, objeto de origem (para detritos), tamanho pela seção reta de radar (RCS) e parâmetros orbitais (altitude, perigeu, apogeu, inclinação, período). O SATCAT público só informa RCS para 34% dos objetos; os demais ficam como "Desconhecido".
#
# **Cálculo das arestas** (`src/conjuncoes.py`). Comparar 370 milhões de pares a cada instante é inviável, então:
# 1. todos os objetos são propagados com **SGP4** (biblioteca `sgp4`) numa grade de 20 s ao longo de 24 h;
# 2. em cada instante, uma *k-d tree* seleciona os pares a menos de 170 km — raio que garante não perder nenhum par capaz de chegar a 5 km antes da amostra seguinte, dado que a velocidade relativa em LEO não passa de ~16 km/s;
# 3. para cada candidato, o movimento relativo é tratado como retilíneo em torno da amostra, o que dá a distância mínima em forma fechada;
# 4. fica registrada, por par, a menor distância da janela, o instante e a velocidade relativa.
#
# Pares com velocidade relativa abaixo de 0,1 km/s foram descartados: são objetos acoplados ou em formação (módulos da ISS e da estação chinesa, naves atracadas), não conjunções. No peso, $d_{\min}$ tem piso de 100 m, bem abaixo da precisão dos TLEs.
#
# **Limitação importante.** TLEs têm erro de posição da ordem de 1 km, que cresce com o tempo de propagação. As arestas não são previsões de colisão: são uma medida estatística de *quem compartilha espaço com quem*. Além disso, satélites ativos manobram para evitar conjunções, e isso não está nos dados.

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

# %%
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

comp = (nos.groupby("classe").agg(objetos=("norad", "size"), alt_mediana_km=("altitude_km", "median"),
                                  incl_mediana=("inclinacao_deg", "median"))
        .loc[CLASSES])
comp["%"] = 100 * comp.objetos / comp.objetos.sum()
display(comp)

# %%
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

# %% [markdown]
# Satélites ativos são 59% dos nós e ficam quase todos numa faixa estreita em torno de 470 km (megaconstelações). O lixo — um terço dos nós — está mais alto, com mediana perto de 840 km, onde o arrasto atmosférico é fraco demais para limpá-lo em tempo útil. No mapa orbital aparecem as "ruas" de inclinação mais usadas: 53° (Starlink), 97–99° (órbitas heliossíncronas) e 65–83° (herança soviética).

# %% [markdown]
# ## 3. Propriedades da rede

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

# %%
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

# %% [markdown]
# **Rede esparsa, com componente gigante.** São 50 676 arestas entre 27 216 nós, grau médio 3,72. A componente gigante reúne 74% dos nós; 17% são isolados (nenhuma aproximação abaixo de 5 km no dia) e a segunda maior componente tem só 13 nós.
#
# **Não é uma rede aleatória homogênea.** Um grafo de Erdős–Rényi com o mesmo grau médio teria 97% dos nós na componente gigante e distância média de 7,8; a rede orbital tem 74% e 9,7, com diâmetro de pelo menos 50. A distribuição de grau é muito mais larga que a de Poisson (variância/média = 6,5; grau máximo 47, onde Poisson praticamente não passaria de 15), mas também não é lei de potência: a cauda cai abruptamente perto de $k \approx 40$. A explicação é que a rede mistura populações com densidades muito diferentes — os satélites ativos têm cauda longa, os detritos ficam próximos de Poisson.
#
# **Quase sem triângulos.** O clustering (0,003) é 19 vezes o de um grafo aleatório equivalente, mas minúsculo em termos absolutos. Faz sentido físico: uma aresta é um cruzamento rápido entre duas órbitas, e A cruzar B e B cruzar C não aproxima A de C. Por isso a rede não se parece com um grafo geométrico, apesar de nascer de distâncias.
#
# **Checagem do método.** Se os objetos se cruzam como um fluxo uniforme, o número de pares com $d_{\min} < d$ deve crescer com a área do alvo, $\propto d^2$. O expoente ajustado é 2,11 — a triagem se comporta como esperado em duas ordens de grandeza de distância.
#
# **São encontros violentos.** A velocidade relativa mediana é 12,2 km/s e 67% das arestas estão acima de 10 km/s: quase todas as conjunções são cruzamentos entre planos orbitais diferentes, não ultrapassagens lentas. O pico em ~14,5 km/s corresponde a encontros quase frontais.

# %% [markdown]
# ### 3.1 Sensibilidade ao limiar Δd: a transição de percolação
#
# O limiar de 5 km é uma escolha. Como guardamos todas as aproximações até 10 km, dá para reconstruir a rede para qualquer $\Delta d$ menor e observar como a componente gigante aparece — uma percolação de arestas controlada por um parâmetro físico.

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
# O grau médio cresce com $\Delta d^2$ e cruza $\langle k\rangle = 1$ perto de 3 km. Num grafo aleatório esse seria o ponto exato em que a componente gigante surge. Aqui a transição é mais suave e começa antes: com $\Delta d = 2$ km ($\langle k\rangle = 0{,}41$) já existe uma componente com 6,7% dos nós, e com $\Delta d = 5$ km ela tem 74%, menos que os 97% do caso aleatório.
#
# As duas diferenças têm a mesma causa: a densidade não é uniforme. A camada de 450–500 km percola sozinha muito antes do resto, e as regiões rarefeitas (acima de 1000 km) demoram a se ligar. O valor $\Delta d = 5$ km coloca a rede claramente acima da transição, mas longe da saturação — é uma região em que a topologia ainda distingue bem regiões densas de regiões esparsas.

# %% [markdown]
# ## 4. Quem é o "paciente zero"? Centralidades
#
# Calculamos grau, força (soma dos pesos), PageRank ponderado, intermediação (aproximada por amostragem de 400 pivôs) e *k-core*. Como a pergunta é sobre impacto em satélites operacionais, contamos também quantos **vizinhos ativos** cada nó tem.
#
# Um satélite ativo pode manobrar; um objeto morto, não. Por isso o "paciente zero" é procurado entre os objetos **passivos** (detritos, corpos de foguete e satélites inativos).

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

# %% [markdown]
# **Os hubs estão todos no mesmo lugar.** A faixa de 450–500 km tem 37% dos nós e 69% das arestas, com grau médio 7,0 — quase o dobro da média global; nenhuma outra faixa passa de 3. Os maiores valores de PageRank são de pequenos satélites em órbita heliossíncrona (97°) entre 460 e 490 km: eles cruzam, a cada volta, os planos a 53° e 43° da Starlink. O maior grau da rede é do SHIYAN-6 01, com 47 conjunções em um dia.
#
# **O paciente zero é o COSMOS 1862**, um satélite soviético lançado em 1987, inativo, a 466 km e 82,5° de inclinação: 39 vizinhos, todos satélites ativos. Ele reúne as três condições do pior caso — está dentro da camada mais povoada, cruza todos os planos dela por causa da inclinação alta e não manobra. A lista de candidatos tem o mesmo perfil: fragmentos da colisão Cosmos 2251 × Iridium 33 (2009) que já decaíram até essa altitude, estágios de foguete soviéticos e restos do CZ-6A chinês.
#
# **Grau e intermediação contam histórias diferentes.** No top 1% por PageRank, 88% são satélites ativos; no top 1% por intermediação, os ativos caem para 44% e os detritos sobem para 44%. Os detritos têm poucas conexões, mas órbitas excêntricas que atravessam várias camadas: são as pontes entre regiões que de outro modo não se tocariam. Isso importa para a cascata — é por eles que um problema numa camada chega a outra.
#
# As centralidades locais são quase redundantes (Spearman de 0,94 entre grau, força e *k-core*). O número de vizinhos ativos se correlaciona pouco com PageRank (0,43), o que justifica usá-lo como critério próprio.

# %% [markdown]
# ## 5. Comunidades orbitais (Louvain)
#
# O algoritmo de Louvain foi aplicado à rede ponderada. Para saber se a modularidade encontrada significa alguma coisa, comparamos com um modelo nulo de configuração (mesmos graus, ligações embaralhadas): redes esparsas produzem modularidade alta mesmo sem estrutura real.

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
# **A estrutura de comunidades é real, e é orbital.** A modularidade é 0,69, contra 0,48 no modelo nulo. As 43 comunidades com 30 nós ou mais cobrem 73% da rede. A comunidade a que um nó pertence explica 72% da variância de altitude e 37% da de inclinação, e praticamente nada da orientação do plano (RAAN): as comunidades são **cascas de altitude**, não planos orbitais.
#
# Há dois regimes bem distintos:
#
# - **Camadas de megaconstelação** (C0–C4): cada uma com 1300 a 2200 nós, 97–98% satélites ativos, espessura de 0 a 3 km (!) em torno de 463–465 km (53°) e 483 km (43°). Grau médio perto de 9 nas de 53°. São as regiões mais densas da rede por larga margem.
# - **Nuvens de lixo** (C5, C7, C9, C10, C11): 430 a 1100 nós, 70–80% detritos, entre 770 e 860 km e inclinação próxima de 99° — a faixa heliossíncrona onde estão os restos do Fengyun-1C (teste antissatélite de 2007) e de vários estágios de foguete. São cascas espessas (IQR de 110 a 200 km), com grau médio de 2,6 a 2,8 e cerca de 80% das arestas internas.
#
# Respondendo à pergunta: a densidade de conexões **não** é homogênea. Há um pico estreito e muito alto em 450–500 km e um platô largo e baixo em 750–900 km, com um vale entre eles. O primeiro é feito de satélites que manobram; o segundo, de objetos que não manobram e que vão continuar lá por séculos.

# %% [markdown]
# ## 6. Percolação, resiliência e a cascata de Kessler
#
# ### 6.1 Remoção de nós: falha aleatória × ataque dirigido
#
# Percolação clássica: removemos nós progressivamente e medimos a fração que resta na componente gigante. Aqui remover um nó tem interpretação direta — é tirar o objeto de órbita (reentrada, ou remoção ativa de detritos). Comparamos remoção aleatória com ataques dirigidos por grau, PageRank e intermediação, e com um cenário realista em que só objetos passivos podem ser removidos.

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
# **A rede é robusta a falhas e não tem um ponto fraco evidente.** Sob remoção aleatória a componente gigante encolhe devagar e ainda existe com metade dos nós removidos (o critério de Molloy–Reed prevê colapso só em 89%). Os ataques dirigidos são mais eficientes, mas precisam de muito: 27% dos nós por grau, 40% por PageRank. Não existe o efeito das redes livres de escala, em que tirar 1–2% dos hubs desmonta tudo — porque aqui os hubs não são nós especiais, são *todos* os moradores de uma camada densa.
#
# O PageRank é o melhor critério no começo (S cai de 0,74 para 0,41 com 10% removidos), o grau é o que colapsa a rede primeiro.
#
# **Remover só o lixo não desfaz a teia.** Na curva pontilhada, tirar os 7% de objetos passivos mais conectados derruba S para 0,44 — é o trecho mais eficiente de todas as curvas, porque os detritos são as pontes entre camadas. Mas daí em diante a curva estaciona em 0,38, mesmo depois de remover *todo* o lixo catalogado: o que sobra é a camada de satélites ativos, conectada por si só. Em termos práticos: a remoção ativa de detritos isolaria as camadas umas das outras, mas a proximidade dentro das megaconstelações só é controlada por coordenação e manobras.

# %% [markdown]
# ### 6.2 Fragmentação: o que acontece quando um nó é destruído?
#
# A proposta previa substituir um nó destruído por *k* nós com órbitas ligeiramente perturbadas. Fizemos isso fisicamente (`src/cascata.py`): o objeto é propagado até o instante da ruptura, cada fragmento recebe um impulso de direção aleatória e módulo log-normal (mediana de 80 m/s, ordem de grandeza típica de fragmentos rastreáveis), e os fragmentos são propagados por 24 h contra todo o catálogo, com o mesmo critério de aresta ($d_{\min} < 5$ km).
#
# - **Experimento A** — 40 objetos passivos de graus variados, 50 fragmentos cada: o grau na rede prevê o estrago da ruptura?
# - **Experimento B** — o paciente zero, com até 200 fragmentos: como a rede muda?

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

# %% [markdown]
# **A centralidade prevê o alcance da fragmentação.** A correlação de Spearman entre o grau do objeto intacto e o número de objetos alcançados pela sua nuvem é 0,72 ($p \approx 10^{-7}$). Os cinco hubs testados alcançam de 360 a 450 objetos com 50 fragmentos; objetos de grau baixo em órbitas altas, menos de 50. A rede construída só com objetos intactos identifica corretamente onde uma ruptura seria pior — esse era o pressuposto da pergunta do "paciente zero", e ele se confirma.
#
# **Um nó vira centenas.** O COSMOS 1862 intacto tem 39 vizinhos. Com 50 fragmentos, a nuvem passa a menos de 5 km de 525 objetos em um dia; com 200 fragmentos, de 1579, dos quais 1457 são satélites ativos — 9% de todos os satélites em operação. Todos os fragmentos têm pelo menos uma conjunção. O crescimento é quase linear em *k* (um pouco menos, porque os alvos começam a se repetir).
#
# Cada fragmento, individualmente, tem menos conjunções que o objeto original (cerca de 13 contra 39): o impulso torna as órbitas excêntricas e os fragmentos passam só parte do tempo dentro da camada densa. O dano vem da multiplicação, não de cada pedaço.
#
# **A topologia global quase não muda.** A ruptura com 200 fragmentos acrescenta 5% de arestas e a componente gigante passa de 20 132 para 20 572 nós. Uma única fragmentação não leva a rede a nenhuma "degradação catastrófica de conectividade"; ela cria um hub local muito maior que qualquer um que existia. A nuvem também vaza: 90% dos alvos estão entre 460 e 572 km, uma faixa de mais de 100 km a partir de um objeto que ocupava uma camada de poucos quilômetros.

# %% [markdown]
# ### 6.3 Reação em cadeia: existe um ponto crítico?
#
# Para haver reação em cadeia, os fragmentos precisam atingir outros objetos, que se fragmentam por sua vez. Colisões reais exigem distâncias de metros, raras demais para aparecer em 24 h de simulação. Usamos então um **raio de impacto** $d_{hit}$ como parâmetro de controle: um objeto intacto é considerado atingido se um fragmento passar a menos de $d_{hit}$ com velocidade relativa acima de 1 km/s, e se rompe em $k = 100$ fragmentos no início do dia seguinte. Cada geração dura um dia, e os fragmentos antigos continuam em órbita.
#
# Isso é um processo de ramificação. O número de reprodução é $R = k \cdot A \cdot d_{hit}^2 \cdot T$, onde $A$ é a taxa de impactos por fragmento por km² de alvo por dia, medida na simulação. A cascata cresce se $R > 1$ e se extingue se $R < 1$.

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
A_fit = np.sum(hits * ds ** 2) / np.sum(ds ** 4)                             # hits ≈ A · d²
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
# **A taxa de impactos segue a lei esperada.** O número de impactos por fragmento cresce com $d_{hit}^2$, com $A \approx 0{,}52$ km⁻²·dia⁻¹ para a nuvem do COSMOS 1862. Isso fixa a fronteira crítica: para $k = 100$ e janela de um dia, o raio crítico é de cerca de **140 m**.
#
# **A simulação de várias gerações reproduz a transição.** Com $d_{hit} = 100$ m (abaixo do crítico) a cascata destrói 5 objetos e se extingue na quarta geração. Com 200 m (logo acima) ela cresce devagar: 33 objetos em quatro dias. Com 500 m são 643 em três dias, e com 1 km, 1267 em dois — crescimento exponencial, em que cada geração multiplica a anterior. Uma mudança de fator 2 no raio separa um evento que se apaga sozinho de uma reação em cadeia: é o comportamento de limiar que define a Síndrome de Kessler.
#
# **E no mundo real?** Colisões físicas exigem raios de metros, não de centenas de metros. Extrapolando $R = k A d^2 T$ para um raio combinado de 5 m, uma nuvem de 1000 fragmentos nessa camada causaria cerca de 5 colisões secundárias por ano, se nenhum satélite manobrasse. O tempo para $R$ chegar a 1 é de aproximadamente 2 anos para $k = 100$ e de 2 a 3 meses para $k = 1000$. A cascata real, portanto, não se desenrola em dias: cada "geração" leva de meses a anos.
#
# Isso muda a leitura do resultado. A 466 km o arrasto atmosférico remove fragmentos em um prazo da mesma ordem (poucos anos), e os satélites ativos — que são quase todos os alvos ali — desviam. A camada das megaconstelações é a mais conectada da rede, mas também a que se limpa sozinha. Entre 750 e 900 km a densidade de conjunções é menor, porém os fragmentos ficam em órbita por séculos e os alvos são lixo que não manobra: é lá que o produto $R$ acumulado no tempo é mais preocupante. A topologia de um dia mostra **onde** a cascata começaria mais rápido; **onde ela se sustentaria** depende também do tempo de permanência em órbita, que este modelo não inclui.

# %% [markdown]
# ## 7. Assortatividade: o risco se mistura ou se segrega?
#
# O coeficiente de assortatividade de Newman mede se as arestas ligam nós parecidos ($r > 0$) ou diferentes ($r < 0$). Para atributos categóricos, comparamos com um nulo em que os rótulos são embaralhados entre os nós. As matrizes de mistura mostram a razão entre o número de arestas observado entre dois grupos e o esperado se as ligações fossem ao acaso, dados os graus.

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
# **O risco é fortemente segregado.** Todos os atributos categóricos são assortativos, com z-scores acima de 90. Os mais fortes são faixa de altitude (0,75) e status operacional (0,68); país é o mais fraco (0,24). A assortatividade de altitude como variável contínua é 0,96 — esperado, já que dois objetos só se encontram se compartilham altitude, e é ela que arrasta as demais: objetos do mesmo tipo, época e dono tendem a estar na mesma camada.
#
# Duas exceções reveladoras:
# - **Grau: $r = 0{,}002$.** Hubs não se ligam preferencialmente a hubs nem a nós periféricos.
# - **Inclinação: $r = -0{,}18$.** A rede é *dis*assortativa em inclinação: conjunções acontecem entre objetos de planos diferentes, que se cruzam em ângulo — o que também explica as velocidades relativas altas.
#
# **Ativos encontram ativos; lixo encontra lixo.** 71% das arestas ligam dois satélites ativos (1,2× o esperado) e 13% ligam dois detritos (3,6× o esperado). Arestas entre satélite ativo e detrito são só 8% do total, um quarto do que o acaso daria. Sozinha, a Starlink responde por 52% das arestas da rede (pares Starlink–Starlink), e 72% das arestas têm ao menos um Starlink.
#
# **Mas a exposição ao lixo é muito desigual entre constelações.** Por 1000 satélites, a Starlink tem 156 conjunções diárias com lixo; a Qianfan tem 1022, a Kuiper 801 e os satélites fora de constelações 730. A diferença é de altitude: a Starlink opera abaixo das grandes nuvens de detritos, as outras estão mais perto ou dentro delas. A última matriz responde à pergunta da proposta sobre eventos específicos:
# - o **Fengyun-1C** (teste antissatélite chinês de 2007) é a maior fonte isolada, com 15% de todas as conjunções lixo–ativo, e atinge sobretudo constelações chinesas (Qianfan, Yaogan) e a Kuiper;
# - os fragmentos de estágios **CZ-6A** (lançados em 2022 e 2024 e rompidos em órbita) vêm logo atrás, com 14%;
# - a **OneWeb**, a 1200 km, quase não vê Fengyun nem CZ-6A; o lixo dela é outro: estágios soviéticos SL-14 e americanos Delta 1, das décadas de 1960–80.
#
# Por país, objetos chineses e russos/soviéticos se encontram entre si 2,5× mais que o esperado (dividem a faixa de 700–900 km), e ambos encontram objetos dos EUA cerca de metade do esperado. O par UK–UK (64×) é a OneWeb cruzando seus próprios planos perto dos polos.

# %% [markdown]
# ## 8. Visualização e exportação da rede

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

# %% [markdown]
# ## 9. Conclusão
#
# Construímos, com dados públicos, a rede de proximidade de todos os 27 216 objetos catalogados em órbita baixa com elementos orbitais disponíveis, e 50 676 conjunções abaixo de 5 km em um único dia.
#
# 1. **Paciente zero.** Os hubs de risco não estão espalhados: concentram-se na camada de 450–500 km, que tem 37% dos objetos e 69% das conjunções. Entre os objetos que não manobram, o mais central é o satélite inativo COSMOS 1862, com 39 satélites ativos na vizinhança. A simulação de fragmentação confirma que o grau na rede prevê o alcance de uma ruptura (ρ = 0,72).
# 2. **Comunidades.** A rede tem estrutura modular real (Q = 0,69 contra 0,48 do modelo nulo), organizada em cascas de altitude. Há dois regimes: camadas finíssimas e densas de megaconstelações, e nuvens espessas de lixo entre 750 e 900 km.
# 3. **Cascata.** Uma única ruptura não degrada a conectividade global; ela multiplica o alcance local — de 39 para mais de 1500 objetos no caso do paciente zero com 200 fragmentos. A reação em cadeia tem um ponto crítico bem definido, $R = k A d^2 T = 1$. Na camada mais densa, com 100 fragmentos por ruptura e gerações de um dia, o raio de impacto crítico é de ~140 m; abaixo dele a cascata se extingue, acima cresce exponencialmente. Com raios de colisão reais, cada geração leva de meses a anos.
# 4. **Assortatividade.** O risco é segregado por altitude e, por consequência, por status, tipo e constelação. Satélites ativos se aproximam sobretudo de outros satélites ativos; a exposição ao lixo depende da altitude de operação e varia quase sete vezes entre constelações.
#
# A rede não é livre de escala e resiste tanto a falhas aleatórias quanto a ataques dirigidos: é preciso remover mais de um quarto dos nós para desmontá-la. A consequência prática é que não há um punhado de objetos cuja remoção resolveria o problema. Remover os detritos mais conectados isola as camadas entre si — o que limita a propagação de uma cascata —, mas o congestionamento dentro da camada das megaconstelações é de outra natureza e depende de coordenação entre operadores.
#
# **Limitações.** (i) TLEs têm precisão de ~1 km e a janela é de um único dia: as arestas medem compartilhamento de espaço, não probabilidade de colisão calibrada. (ii) Satélites ativos manobram, e a maior parte das arestas da rede é entre eles; o risco real desses pares é menor que o topológico. (iii) Só entram objetos catalogados (acima de ~10 cm) e com TLE público; a população de 1 a 10 cm, estimada em mais de um milhão, é letal e invisível aqui. (iv) O modelo de fragmentação é simplificado (sem massa nem área dos fragmentos, sem decaimento por arrasto), e a extrapolação para raios de colisão reais supõe que a taxa continua proporcional a $d^2$ três ordens de grandeza abaixo do que foi simulado.
#
# **Ferramentas.** Python com `sgp4` (propagação), `scipy` (k-d tree), `pandas`, `NetworkX` (métricas e Louvain), `matplotlib` e `pyvis`. A biblioteca `skyfield`, citada na proposta, não foi necessária: ela usa o mesmo `sgp4` internamente e a versão vetorizada direta é muito mais rápida. A rede completa está exportada em GEXF para o Gephi.
