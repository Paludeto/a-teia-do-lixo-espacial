<div align="center">

# A Teia do Lixo Espacial

**Rede de Proximidade Orbital e Risco de Cascata de Kessler na Órbita Baixa da Terra**

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Licença: GPL v3](https://img.shields.io/badge/Licen%C3%A7a-GPLv3-blue.svg)](LICENSE)
[![Dados: CelesTrak](https://img.shields.io/badge/Dados-CelesTrak-1F4E79)](https://celestrak.org/)
[![NetworkX](https://img.shields.io/badge/Grafos-NetworkX-orange)](https://networkx.org/)
[![Propagação: SGP4](https://img.shields.io/badge/Propaga%C3%A7%C3%A3o-SGP4-6A1B9A)](https://pypi.org/project/sgp4/)

[English](README.md) · **Português (Brasil)**

</div>

---

<p align="center">
  <img src="docs/images/rede-paciente-zero.png" alt="Vizinhança de dois saltos do COSMOS 1862, o objeto passivo mais central da rede de conjunções" width="70%" />
</p>

## Visão Geral

A órbita baixa da Terra (LEO) está lotada de satélites ativos, satélites mortos, estágios de foguete e fragmentos de explosões e colisões anteriores, todos a mais de 27.000 km/h. Em 1978, Donald Kessler mostrou que, acima de uma densidade crítica, cada colisão gera fragmentos suficientes para causar novas colisões — uma reação em cadeia conhecida como **Síndrome de Kessler**.

Este repositório trata o problema como uma **rede**. Cada objeto catalogado em LEO é um nó, e dois objetos são ligados quando passam a menos de **5 km** um do outro numa janela de 24 horas. O projeto foi desenvolvido para a disciplina de **Ciência das Redes** da **UTFPR – Curitiba**, ministrada pelo Prof. Ricardo Lüders.

O estudo responde a quatro perguntas:

- **Paciente zero** — quais objetos são hubs de risco, cuja destruição atingiria mais satélites?
- **Comunidades orbitais** — o risco é homogêneo ou se concentra em faixas de altitude e inclinação?
- **Cascata de Kessler** — o que acontece quando um hub se parte em *k* fragmentos? Existe um ponto crítico?
- **Assortatividade** — o risco se concentra por tipo de objeto, país ou constelação?

---

## Principais Resultados

| Métrica | Valor |
| :--- | :--- |
| Nós (objetos catalogados em LEO) | **27.216** |
| Arestas (pares a menos de 5 km em 24 h) | **50.676** |
| Grau médio / componente gigante | **3,72** / **74%** dos nós |
| Fração das conjunções na faixa de 450–500 km | **69%** (com 37% dos objetos) |
| Objeto passivo mais central ("paciente zero") | **COSMOS 1862**, satélite soviético inativo a 466 km, 39 vizinhos |
| Modularidade de Louvain (modelo nulo de configuração) | **0,69** (0,48) |
| Nós removidos por grau para desmontar a rede | **27%** |
| ρ de Spearman, grau × alcance da nuvem de fragmentos | **0,72** |
| Raio de impacto crítico da cascata (k = 100, 1 dia) | **≈ 140 m** |
| Assortatividade por faixa de altitude / status / país | **0,75** / **0,68** / **0,24** |

- **O risco é estrutural, não de poucos hubs.** A rede não é livre de escala: os hubs são todos os moradores da camada lotada das megaconstelações, e é preciso remover um quarto dos objetos para desmontá-la.
- **As comunidades são cascas de altitude.** Camadas finas e densas de megaconstelações perto de 465–485 km e nuvens espessas de lixo entre 770 e 860 km; os detritos funcionam como pontes entre elas.
- **A posição na rede prevê o estrago.** Objetos de grau maior geram nuvens de fragmentos que alcançam mais objetos. Partir o COSMOS 1862 em 200 pedaços leva seu alcance de 39 para 1.579 objetos em um dia.
- **A reação em cadeia tem um limiar.** Abaixo de um raio de impacto crítico a cascata se apaga; acima dele, cresce exponencialmente. Com raios de colisão reais, cada geração leva de meses a anos.

<p align="center">
  <img src="docs/images/robustez.png" alt="Fração dos nós na componente gigante em função dos nós removidos, para falha aleatória e ataques dirigidos" width="48%" />
  <img src="docs/images/cascata-kessler.png" alt="Fronteira crítica e crescimento da cascata simulada para quatro raios de impacto" width="48%" />
</p>

---

## Metodologia

```mermaid
flowchart LR
    A["CelesTrak<br/>GP/TLE + SATCAT"] --> B["Catálogo LEO<br/>(27.216 objetos)"]
    B --> C["Propagação SGP4<br/>24 h, passo de 20 s"]
    C --> D["Triagem por k-d tree<br/>+ d_min em forma fechada"]
    D --> E["Grafo G = (V, E)<br/>aresta se d_min < 5 km<br/>w = 1 / d_min"]
    E --> F["Centralidades<br/>Louvain<br/>Percolação<br/>Assortatividade"]
    E --> G["Simulação de<br/>fragmentação e cascata"]
```

1. **Dados.** Elementos orbitais (GP/TLE) e o catálogo SATCAT foram baixados do CelesTrak em 14/11/2026. Foram removidos objetos com apogeu acima de 2.000 km, elementos com mais de 10 dias ou sem registro no SATCAT. Os nós são enriquecidos com classe, status operacional, país, constelação, origem do detrito e seção reta de radar.
2. **Arestas.** Todos os objetos são propagados com SGP4 a partir de 14/11/2026 12:00 UTC por 24 h. A cada passo, uma k-d tree encontra os pares candidatos, e a distância mínima é calculada em forma fechada supondo movimento relativo retilíneo entre amostras. Pares com velocidade relativa abaixo de 0,1 km/s (objetos acoplados ou em formação) são descartados.
3. **Análise de redes.** Grau, PageRank, intermediação, comunidades de Louvain, percolação por remoção de nós (aleatória e dirigida) e assortatividade de Newman, cada uma comparada a um modelo nulo.
4. **Simulação.** A fragmentação aplica a cada pedaço um impulso isotrópico de módulo log-normal (mediana de 80 m/s) e propaga a nuvem contra todo o catálogo. A cascata é modelada como um processo de ramificação em gerações diárias, com um raio de impacto artificial como parâmetro de controle.

> **Limitações.** Os TLEs têm precisão de cerca de 1 km e a janela cobre um único dia, então as arestas medem compartilhamento de espaço, não probabilidade calibrada de colisão. Satélites ativos manobram, o que não está nos dados. Só entram objetos catalogados (≳ 10 cm), e o modelo de fragmentação ignora massa, área e arrasto.

---

## Estrutura do Projeto

```text
a-teia-do-lixo-espacial/
├── data/
│   └── raw/                    # Retrato congelado do CelesTrak (TLE + SATCAT), 14/11/2026
├── docs/
│   ├── images/                 # Figuras exibidas neste README
│   └── relatorio.pdf           # Relatório escrito
├── src/
│   ├── coleta.py               # Download do CelesTrak, filtro LEO e enriquecimento dos nós
│   ├── conjuncoes.py           # Propagação SGP4 vetorizada e triagem de conjunções
│   ├── construir_rede.py       # Etapa 1: constrói a rede (nós + conjunções)
│   ├── cascata.py              # Modelo de fragmentação e simulação da cascata
│   └── analise.py              # Etapa 2: todas as análises, simulações e figuras
├── requirements.txt
├── README.md                   # Documentação em inglês (padrão)
├── README.pt-BR.md             # Documentação em português
└── LICENSE                     # GNU General Public License v3.0
```

---

## Como Usar

### Pré-requisitos

- **Python 3.10+**

### Instalação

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

### Execução

```bash
# 1. Constrói a rede: catálogo + propagação SGP4 + triagem de conjunções (~2 min)
python src/construir_rede.py

# 2. Roda todas as análises e simulações, imprime as tabelas e salva as figuras
python src/analise.py
```

A etapa 1 grava os nós e as conjunções em `data/processed/`. A etapa 2 imprime todas as tabelas no terminal, salva as figuras em `figures/` e grava em `data/processed/` os resultados das simulações, as métricas por nó (`nos_metricas.csv`) e a rede completa para o [Gephi](https://gephi.org/) (`rede_lixo_espacial.gexf`). As duas pastas são geradas e não ficam no Git. Os resultados estão discutidos em [`docs/relatorio.pdf`](docs/relatorio.pdf).

O retrato do CelesTrak em `data/raw/` **não é baixado de novo** se já existir, o que mantém os resultados reprodutíveis (os TLEs mudam várias vezes por dia). Para refazer o estudo com dados atuais, apague `data/raw/` e ajuste `EPOCA_REF` em `src/construir_rede.py`. As simulações de fragmentação e cascata ficam em cache em `data/processed/` depois da primeira execução; apague `frag_*.csv` e `cascata_*.csv` para simular de novo.

---

## Autores

- **Gabriel Paludeto** — [paludeto@alunos.utfpr.edu.br](mailto:paludeto@alunos.utfpr.edu.br)
- **Julia Romanetto dos Santos** — [juliaromanetto@alunos.utfpr.edu.br](mailto:juliaromanetto@alunos.utfpr.edu.br)

**Uso de IA:** o Claude (Anthropic) foi utilizado como auxílio na geração do código e da metodologia.

## Referências

- Kessler, D. J., & Cour-Palais, B. G. (1978). *Collision frequency of artificial satellites: The creation of a debris belt*. Journal of Geophysical Research, 83(A6), 2637–2646.
- Vallado, D. A., Crawford, P., Hujsak, R., & Kelso, T. S. (2006). *Revisiting Spacetrack Report #3*. AIAA/AAS Astrodynamics Specialist Conference, AIAA 2006-6753.
- Johnson, N. L., Krisko, P. H., Liou, J.-C., & Anz-Meador, P. D. (2001). *NASA's new breakup model of EVOLVE 4.0*. Advances in Space Research, 28(9), 1377–1384.
- Blondel, V. D., Guillaume, J.-L., Lambiotte, R., & Lefebvre, E. (2008). *Fast unfolding of communities in large networks*. Journal of Statistical Mechanics, P10008.
- Newman, M. E. J. (2003). *Mixing patterns in networks*. Physical Review E, 67, 026126.
- Molloy, M., & Reed, B. (1995). *A critical point for random graphs with a given degree sequence*. Random Structures & Algorithms, 6(2–3), 161–180.
- Barabási, A.-L. (2016). *Network Science*. Cambridge University Press.
- Kelso, T. S. *CelesTrak*. [celestrak.org](https://celestrak.org/)

## Licença

Este projeto está licenciado sob a **GNU General Public License v3.0** — veja o arquivo [LICENSE](LICENSE) para mais detalhes.
