# A Teia do Lixo Espacial — Apresentação Final — notas do apresentador

Roteiro de fala de cada slide, na ordem do deck. Tempo total previsto: 8 minutos (cerca de 40 segundos por slide).

## 1 · Introdução

### Slide 1 — A Teia do Lixo Espacial

Boa tarde. Na definição do tema propusemos tratar o lixo espacial como uma rede. Hoje mostramos a rede construída e o que ela diz sobre o risco de uma reação em cadeia em órbita baixa.

### Slide 2 — Uma colisão pode desencadear outras?

A pergunta de fundo é a de Kessler: existe um ponto em que as colisões se alimentam sozinhas? Para chegar nela, dividimos o trabalho nas quatro perguntas da proposta: quem são os hubs, onde o risco se concentra, o que acontece quando um hub é destruído e como o risco se mistura entre tipos de objeto, países e constelações.

## 2 · Metodologia

### Slide 3 — Toda a órbita baixa, em um único dia

A proposta previa uma amostra de uns 500 objetos. Conseguimos usar o catálogo inteiro: 27 mil objetos, 59% satélites ativos e um terço detritos. Há aresta quando dois objetos passam a menos de 5 quilômetros um do outro na janela de 24 horas. A rede é esparsa, tem uma componente gigante com 74% dos nós e quase não tem triângulos, porque uma aresta é um cruzamento rápido entre duas órbitas. A data importa: as posições mudam o tempo todo, então quais pares se encontram depende da janela, que aqui vai do meio-dia UTC de 14 de novembro de 2026 ao meio-dia do dia 15. Os padrões agregados, como a concentração por altitude, não devem depender do dia, mas só testamos este. Na figura: os ativos ficam numa faixa estreita perto de 470 km; o lixo fica mais alto, perto de 840.

### Slide 4 — Dos elementos orbitais ao grafo

Os dados vêm do CelesTrak. Propagamos todos os objetos com SGP4 numa grade de 20 segundos. Comparar 370 milhões de pares a cada instante é inviável, então uma k-d tree seleciona só os pares próximos e a distância mínima sai em forma fechada. A triagem inteira roda em pouco mais de um minuto. Como validação, o número de pares abaixo de uma distância d cresce com d ao quadrado, como se espera fisicamente. Para a cascata, não usamos uma regra abstrata: geramos fragmentos com impulso aleatório e propagamos de verdade.

## 3 · Resultados e discussão

### Slide 5 — O paciente zero é o COSMOS 1862

Os hubs não estão espalhados. A faixa de 450 a 500 km, onde estão as megaconstelações, tem 37% dos objetos e 69% das arestas. Como satélite ativo manobra, procuramos o paciente zero entre os objetos passivos. O mais central é o COSMOS 1862, um satélite soviético morto que fica dentro dessa camada e cruza todos os planos dela. Um detalhe: por PageRank os hubs são satélites ativos, mas por intermediação quase metade são detritos, porque as órbitas excêntricas deles ligam camadas diferentes.

### Slide 6 — As comunidades são cascas de altitude

O Louvain encontra modularidade de 0,69. Como rede esparsa sempre dá modularidade alta, comparamos com um modelo de configuração, que dá 0,48: a estrutura é real. E ela é orbital: a comunidade explica 72% da variância de altitude. Aparecem dois regimes. Camadas finíssimas de megaconstelações, com 98% de satélites ativos e grau médio perto de 9. E nuvens espessas de lixo entre 770 e 860 km, com 70 a 80% de detritos, onde estão os restos do Fengyun-1C. A densidade de conexões não é homogênea.

### Slide 7 — Não existe um ponto fraco evidente

Na percolação, remover um nó é tirar o objeto de órbita. A rede não é livre de escala: não há meia dúzia de hubs que, removidos, desmontem tudo. É preciso tirar 27% dos nós por grau. A curva pontilhada é o cenário realista, em que só o lixo pode ser removido. Tirar os 7% de detritos mais conectados é muito eficiente, porque eles são as pontes entre camadas. Mas depois a curva estaciona: mesmo sem nenhum lixo, a camada das megaconstelações continua conectada.

### Slide 8 — Um nó destruído vira centenas

Simulamos a destruição de 40 objetos passivos, com 50 fragmentos cada. O grau do objeto na rede prevê quantos objetos a nuvem alcança, com correlação de 0,72. Isso valida a ideia de paciente zero. No caso do COSMOS 1862, com 200 fragmentos a nuvem passa a menos de 5 km de 1.579 objetos em um dia, dos quais 1.457 são satélites ativos, 9% de todos os que estão em operação. Mas a conectividade global quase não muda. Uma ruptura sozinha não colapsa a rede; ela cria um hub local enorme.

### Slide 9 — A reação em cadeia tem um limiar

Para haver cascata, os fragmentos precisam atingir outros objetos. Colisões reais exigem metros, raras demais para simular em dias, então usamos um raio de impacto como parâmetro de controle. Vira um processo de ramificação, com número de reprodução R. Na camada mais densa o raio crítico é de uns 140 metros. Abaixo dele a cascata se apaga; acima, cresce exponencialmente. Extrapolando para raios reais, cada geração leva de meses a anos. E nessa altitude o arrasto limpa os fragmentos num prazo parecido. A rede mostra onde a cascata começaria mais rápido; onde ela se sustenta depende também do tempo de permanência em órbita.

### Slide 10 — Ativos encontram ativos, lixo encontra lixo

O risco é fortemente segregado, e quem manda é a altitude. Arestas entre satélite ativo e detrito são só 8% do total, um quarto do que o acaso daria. Mas a exposição ao lixo varia quase sete vezes entre constelações. A Starlink opera abaixo das grandes nuvens de detritos; Qianfan e Kuiper estão mais perto delas. O Fengyun-1C, o teste antissatélite chinês de 2007, é a maior fonte isolada, com 15% das conjunções entre lixo e satélites ativos.

### Slide 11 — O que os resultados dizem juntos

Juntando os resultados. O risco está em camadas, não em objetos isolados. Os detritos têm poucas conexões, mas ligam as camadas, então removê-los limita a propagação de uma cascata. Dentro da camada das megaconstelações o que controla o risco é coordenação e manobra. E um ponto de discussão importante: a rede de um dia mostra onde a cascata começaria mais rápido, que é a 465 km. Mas ali o arrasto remove fragmentos em poucos anos. Entre 750 e 900 km a densidade é menor, só que o lixo permanece por séculos. Onde a cascata se sustenta depende do tempo de permanência em órbita, que o nosso modelo não inclui.

## 4 · Conclusão

### Slide 12 — O risco é estrutural, não de poucos hubs

Para concluir: a rede não é livre de escala e não tem um punhado de nós cuja remoção resolva o problema. O risco é estrutural, de camadas inteiras. A centralidade na rede prevê o estrago de uma ruptura, e a reação em cadeia tem um limiar bem definido. As limitações principais: TLEs têm erro de cerca de um quilômetro e usamos um único dia, então as arestas medem quem divide espaço com quem, não probabilidade de colisão. Satélites ativos manobram. Só vemos objetos catalogados. E o modelo de fragmentação é simplificado. Obrigado.
