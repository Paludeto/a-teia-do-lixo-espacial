# A Teia do Lixo Espacial

Projeto final de **Ciência das Redes** (UTFPR Curitiba, Prof. Ricardo Lüders) —
Gabriel Paludeto e Julia Romanetto dos Santos.

Rede de proximidade orbital entre todos os objetos catalogados em órbita baixa (LEO):
cada nó é um satélite, corpo de foguete ou detrito; há aresta entre dois objetos quando a
distância mínima entre eles, numa janela de 24 h, fica abaixo de Δd = 5 km; o peso é
`w = 1 / d_min`.

## Entregáveis

| Arquivo | O que é |
|---|---|
| `relatorio.ipynb` / `relatorio.html` | Relatório escrito (introdução, rede, metodologia, resultados, conclusão), já executado |
| `slides/apresentacao.html` | Slides da apresentação final; abre em qualquer navegador (setas para navegar, imprimir para gerar PDF) |
| `figures/` | Figuras do relatório em PNG (para os slides) e `rede_paciente_zero.html` (rede interativa, pyvis) |
| `data/processed/nos.csv` | Nós com elementos orbitais e metadados |
| `data/processed/conjuncoes.csv` | Todos os pares com `d_min < 10 km` (distância, instante e velocidade relativa) |
| `data/processed/nos_metricas.csv` | Nós + centralidades + comunidade de Louvain |
| `data/processed/rede_lixo_espacial.gexf` | Rede completa para abrir no Gephi |

## Como reproduzir

```bash
python -m venv .venv
.venv\Scripts\pip install -r requirements.txt

.venv\Scripts\python src\construir_rede.py     # coleta (com cache) + propagação SGP4 + triagem (~2 min)
.venv\Scripts\python src\gerar_notebook.py     # monta relatorio.ipynb a partir de src/relatorio_celulas.py
.venv\Scripts\python -m jupyter nbconvert --to notebook --execute relatorio.ipynb --output relatorio.ipynb --ExecutePreprocessor.timeout=3600
.venv\Scripts\python -m jupyter nbconvert --to html relatorio.ipynb
```

Os dados brutos do CelesTrak ficam em `data/raw` e **não são baixados de novo** se já existirem
— isso mantém os resultados reprodutíveis (os TLEs mudam várias vezes por dia). Para refazer o
estudo com dados atuais, apague `data/raw` e `data/processed` e ajuste `EPOCA_REF` em
`src/construir_rede.py`. As simulações de fragmentação/cascata também ficam em cache
(`data/processed/frag_*.csv`, `cascata_*.csv`); apague-as para simular de novo.

## Código

| Módulo | Função |
|---|---|
| `src/coleta.py` | Download do CelesTrak (GP/TLE + SATCAT), filtro LEO e enriquecimento dos nós |
| `src/conjuncoes.py` | Propagação SGP4 vetorizada e triagem de conjunções com k-d tree |
| `src/construir_rede.py` | Pipeline que gera `nos.csv` e `conjuncoes.csv` |
| `src/cascata.py` | Modelo de fragmentação e simulação da reação em cadeia |
| `src/relatorio_celulas.py` | Fonte do notebook (texto + análises) |
| `src/gerar_notebook.py` | Converte o arquivo acima em `relatorio.ipynb` |

## Slides

Os slides foram criados como um deck (artifact) do Claude. As fontes editáveis estão em
`slides/project/`: `deck.json` (ordem e título), `deck.css` (estilo compartilhado) e um
arquivo HTML por slide em `slides/project/slides/`, com as notas do apresentador em `<aside>`.

Para editar fora do Claude, altere esses arquivos e gere de novo a versão autônoma:

```bash
.venv\Scripts\python slides\montar.py
```

O script troca as referências internas do artifact (`/_blob/<id>`) pelas figuras de `figures/`.
