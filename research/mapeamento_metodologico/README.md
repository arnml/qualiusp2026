# Mapeamento metodológico (2027-01-02)

Pergunta: que método, publicado em 2025–2026 ou antes, pode dar um ganho quantitativo forte à seleção de evidência
multi-salto no nosso cenário (pool fechado de ~20 passagens do MuSiQue, cross-encoder pequeno, conjunto exato)?

Complementa [mapa_trabalhos.md](../tese_2027_01/mapa_trabalhos.md) e [reading_list.md](../tese_2027_01/reading_list.md).
Cada trabalho tem uma ficha nesta pasta, feita por um modelo. **Nenhum número das fichas foi conferido por uma pessoa.**
Os ganhos e horas que elas propõem são palpites.

## Resposta curta

- **Não achamos método publicado com ganho forte no nosso cenário exato.** A busca não foi exaustiva.
- Os ganhos grandes publicados vêm de: mais dados e codificador maior; recuperação aberta com um LLM no laço; ou
  modelos de 4–8B.
- A referência mais próxima é o Beam Retrieval (NAACL 2024): no dev do MuSiQue-Ans, 20 candidatos, conjunto exato
  77,37 (feixe 1) e 79,31 (feixe 2), contra 53,50 do Ex(SA), com DeBERTa grande (Tabela 3, conferida na fonte,
  [arXiv 2308.08973v2](https://arxiv.org/html/2308.08973v2)). Os nossos números usam outros conjuntos de perguntas,
  e outro treino, então **não são comparáveis diretamente**. O texto do artigo descreve uma parada por limiar, mas o
  avaliador publicado tira o número de saltos do id da pergunta
  ([test_model_tmp.py](https://github.com/canghongjian/beam_retriever/blob/main/test_model_tmp.py)), como o nosso k
  dado. Nenhum experimento nosso mediu a distância nas mesmas perguntas.

## Fichas

| Ficha | Trabalho | Leitura | Comparável ao nosso? |
|---|---|---|---|
| [01](01_are_we_done.md) | Are We Done with Multi-Hop RAG? (Microsoft, 2026) | texto | não: corpus aberto, LLM, F1 de resposta |
| [02](02_mecs.md) | MECS | **não lido** (ACM recusou o acesso automático) | não: 4 escolhas, cobertura |
| [03](03_mag.md) | MAG | texto | não: corpus aberto, 4B |
| [04](04_egr.md) | EGR | **artigo não lido** (SSRN); só o repositório | não: sem treino, k fixo |
| [05](05_gbr.md) | GBR | texto e repositório | não: LLM de 14B, k=5 |
| [06](06_s2lmr.md) | S²LMR | texto | só a definição da métrica; e5-large, ~20 mil exemplos |
| [07](07_grithopper_beam.md) | GRITHopper e Beam Retrieval | texto | Beam Retrieval: mesmo pool |
| [08](08_treino_nos_erros.md) | Recursive Dense Retrieval; Qiu et al. | texto | não: corpus aberto, bi-encoder |
| [09](09_busca.md) | busca por trabalhos fora do mapa | quase tudo parcial | — |

**Não citar:** DualView (2605.18767), RCER (2610.19398) e SG²RAG (2610.15285) foram retirados pelos autores (09).

## Correntes

| Corrente | Exemplos | Cabe numa T4? | O que mostra para nós |
|---|---|---|---|
| Seletor condicionado no que já escolheu, treinado | Beam Retrieval, MECS, S²LMR, MAG | sim, versões pequenas | é o que já fazemos; o ganho grande vem junto de mais dados |
| Nota ou perda de conjunto | SetCE, Gumbel Reranking | sim | ganhos pequenos |
| LLM que escolhe o conjunto | SetR, DPS, OptiSet | em geral não | medem resposta |
| Grafo de entidades com ranqueador leve | PAGE-RAG, GNN-Ret, EGR | sim | ganho cai muito quando o codificador é ajustado |
| Laço com LLM (ponte, sondas, reparo) | GBR, SPARE-RAG | inferência | nomear ou decompor a ponte |
| Treino nos próprios estados | Qiu, Recursive Dense Retrieval | sim | ganho é recuperar após erro |

## O que os autores deixam em aberto

| Trabalho | Limitações e trabalhos futuros declarados |
|---|---|
| Are We Done | sem seção de trabalhos futuros. Sugere estratificar por passagens não nomeadas na pergunta e desenhar testes por número e posição desses saltos; não testou recuperadores iterativos |
| MAG | só inglês, Wikipédia, Qwen3.5; o agente para um salto cedo; estender a outras arquiteturas e idiomas |
| GBR | um par de modelos; exige ponte que seja entidade nomeada; futuro: recuperar de novo usando a ponte |
| S²LMR | sem seção de limitações; futuro: corpora heterogêneos |
| GRITHopper | custo (8×A100); depende de negativos difíceis; parada não treinada junto; futuro: mais dados e alinhar os objetivos |
| Beam Retrieval | custo cresce com o feixe; difícil em domínio aberto |
| Recursive Dense Retrieval | uma rodada de treino; falta índice grande e comparação com decomposição por LLM |
| Qiu et al. | sem seção |
| MECS, EGR | não lidos |

## O que os nossos experimentos já respondem

Várias propostas das fichas foram escritas sem conhecer estes resultados.

| Proposta | Resultado nosso |
|---|---|
| Dar o nome da ponte ao seletor (GBR, extração de span) | [exp25](../../experiments/exp25_oracle_bridge/README.md): a resposta anotada da ponte (47,5) não supera as escolhas do próprio seletor (50,3). Conjunto exato, 3–4 saltos |
| Apagar a passagem errada e escolher de novo | [exp34](../../experiments/exp34_repair_check/README.md): 4,2 pontos, abaixo da marca de 5 |
| Feixe ou recuperação após erro no 1º salto | [exp33](../../experiments/exp33_recovery_room/README.md): espaço de 4,6 pontos, abaixo de 5. Erros em saltos posteriores: 14,9 (exploratório), não fechado |
| Iscas como negativos; negativos "difíceis" | [exp39](../../experiments/exp39_decoy_negatives/README.md): rejeitado (−1,4) |
| Treinar com todos os não apoios | exp39, braço sem marca: +5,4 nas perguntas com iscas (2,5 vezes mais pares) |

## Caminhos

| # | Caminho | É método novo? | Ganho (palpite) | Teste barato que mata |
|---|---|---|---|---|
| A | Linha de base forte: treino inteiro do MuSiQue, todos os negativos, MiniLM e um codificador maior | não | +8 a +20 | curva 1k, 2k, 4k perguntas: se de 1k a 4k subir menos de 3, o limite não são os dados |
| B | Condicionar cada salto na **subpergunta** (a relação pedida), gerada por um modelo pequeno | talvez, no efeito sobre iscas em pool fechado (não procurado a fundo) | +3 a +8 | oráculo: subpergunta anotada contra as escolhas do próprio seletor; se não passar por 5 pontos nas perguntas com iscas, abandonar |
| C | Treino nos próprios estados (Qiu), para erros em saltos posteriores | não, transposição | 0 a +5 | medir primeiro quantos erros são em saltos posteriores no seletor atual |
| D | Softmax sobre o pool inteiro, com o próximo da cadeia como alvo (S²LMR) | não | 0 a +4 | uma semente, só a perda muda; menos de +1, largar |

Leitura nossa:

- **Só A tem chance clara de número forte**, e não é novidade. Ela muda o regime de 1.000 perguntas, que é uma decisão
  sobre a pergunta de pesquisa.
- **B é o candidato a contribuição.** O exp25 mostra que o nome não basta; a subpergunta leva a relação, que é o que
  separa a evidência de uma isca que repete o nome. Ninguém do que lemos testa isso contra iscas. O teto do oráculo não
  foi medido.
- Os dois se somam: A dá a linha de base sobre a qual B precisa ganhar.

## Não lido

MECS (precisa do PDF salvo à mão), o artigo do EGR, e a submissão OpenReview vuh798aNjV. Não foram percorridas as
citações do Beam Retrieval, do MECS e do SetR.

## Ciclos 2 e 3 (2027-01-02): a pergunta pode mudar, desde que continue em multi-salto

| Ficha | Direção | Resultado |
|---|---|---|
| [10](10_ciclo2_corpus_aberto.md) | recuperação em corpus aberto com modelos pequenos | nenhuma candidata; o treino nos próprios estados já foi publicado (2610.40409) |
| [11](11_ciclo2_custo.md) | modelos pequenos no lugar do LLM | nenhuma; já publicado em várias formas |
| [12](12_ciclo2_lacunas.md) | leitor, compressão, fatos, tabelas, português, atalhos | nenhuma com folga confiável, pouca disputa e método novo |
| [13](13_ciclo3_codex.md) | a partir dos nossos resultados | uma pista: verificador que escolhe entre os conjuntos de dois seletores |

Buscas curtas, sem leitura linha a linha. "Nenhuma" quer dizer que não achamos, não que não exista.

**A pista que resta.** Nas perguntas de 3 e 4 saltos do exp26, com a semente 0, o seletor iterativo acha o conjunto
exato em 50,8%, o de uma passada em 38,8%, e escolher o certo entre os dois com o gabarito daria 61,7%
([análise exploratória dos resultados salvos](../tese_2027_01/analise_resultados_salvos/RESULTS.md)). Um cross-encoder
pequeno treinado nas discordâncias tentaria recuperar parte desses 10,9 pontos.

Ressalvas: 10,9 é o teto, não o ganho esperado (o Codex palpita +2 a +5); a comparação justa inclui a **média das notas
dos dois seletores** e um feixe de mesmo custo, que podem ficar com o mesmo ganho; o SetCE já reordena conjuntos
completos e o Beam Retrieval treina com cadeias concorrentes, então a novidade é pequena.
