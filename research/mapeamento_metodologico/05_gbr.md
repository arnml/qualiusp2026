# Ficha 05: Grounded-Bridge Reranking (GBR)

## 1. Identificação
- **Título:** Reranking Misses the Bridge: Diagnosing Multi-Hop RAG Failures with Grounded-Bridge Reranking
- **Autores:** Jeewoo Yoon, Seong Choi, Jinyoung Han (Raondata; Sungkyunkwan University)
- **Ano/venue:** arXiv 2612.06892v1 (4 dez. 2026). O próprio artigo diz ser a versão estendida (apêndices A–J) de um trabalho aceito no AAAI 2027, trilha principal. Não conferi a lista do AAAI.
- **Links:** https://arxiv.org/abs/2612.06892 · código: https://github.com/jeewooyoon-raondata/GBR-AAAI27

## 2. O que foi lido e como
- HTML do arXiv (v1), texto inteiro: corpo, §8 e apêndices A–J, extraído com get_page_text. As figuras 1–4 não foram vistas, só legendas e texto.
- Do repositório: `scripts/grounded_bridge_rerank.py`, `scripts/suite_qa.py`, `src/common/metrics.py`, `FIDELITY.md`, `data/DATASETS.md`, `analysis/REPRODUCIBILITY.md` e os três `results/pools/gb_dense_{musique,hotpot,2wiki}_1000.jsonl`. O resto do código não foi lido.

## 3. Método
- **Entrada:** pergunta e top-50 de um recuperador (denso e5, PropRAG, HopRAG ou HippoRAG2). Saída: 5 passagens, k fixo.
- **Modelo:** Qwen2.5-14B-Instruct-AWQ, zero-shot, temperatura 0. **Não há treino**: sem positivos, negativos nem perdas.
- **Estágio 1 (Grounded Bridge):** uma chamada. O prompt manda decompor em saltos, escrever o número da passagem e a entidade intermediária lida nela, usar essa entidade no salto seguinte e não usar conhecimento externo. Responde JSON `{chain, selected}`, até 5.
- **Estágio 2 (sem LLM):** spaCy `en_core_web_sm` extrai entidades da cadeia (10 tipos, ≥4 caracteres, sem datas, casamento por forma superficial). Passam as com 1 ≤ df no corpus ≤ 5. Insere no máximo 1 passagem do pool que contenha uma delas, na ordem do recuperador.
- **Montagem:** passagens citadas na cadeia (se não houver, o `selected`), mais a inserida, completando até 5 pela ordem do recuperador.
- **Custo:** 1 chamada por pergunta (cerca de 3,2 mil tokens de entrada e 62 de saída, Tabela 6), um NER offline no corpus. Hardware: uma A100 80 GB (§5).

## 4. Contribuição e resultados
Diagnóstico da "ponte invisível à pergunta" e um prompt de cadeia com aterramento por entidade.

**Diagnóstico (PropRAG, MuSiQue):**
- recall@50 − recall@5 = +24,2 pontos; um cross-encoder reduz o número de golds no top-5 (Tabela 1).
- Primeiro salto no top-5 em 83,5% das perguntas, último salto em 60,9% (§3).
- **Sonda causal** (Tabela 2, n=768): anexar a ponte anotada à consulta do cross-encoder leva o último salto de 54,2% para **74,6%** no top-5; ponte de controle dá 51,3%; o primeiro salto quase não muda (85,8 → 86,9). Em 2Wiki (n=247): 43,7 → 98,8.

**MuSiQue, 1.000 perguntas, recall@5 (Tabela 4):**

| Recuperador | base | bge-reranker-large | RankGPT | SetR-ZS | GBR |
|---|---|---|---|---|---|
| PropRAG | 60,8 | 57,5 | 59,9 | 64,9 | **67,2** |
| Denso | 55,2 | 56,0 | 56,9 | 58,5 | **62,1** |
| HopRAG | 51,0 | 54,5 | 56,9 | 57,6 | **61,1** |
| HippoRAG2 | 49,6 | 55,0 | 55,7 | 55,3 | **61,1** |

**Suporte completo@5, MuSiQue (Tabela 16):** GBR 39,6 / 30,2 / 31,2 / 33,7 (PropRAG, denso, HopRAG, HippoRAG2), contra 36,4 / 24,5 / 26,1 / 25,4 do SetR-ZS.

- GBR lidera recall@5 nas 16 células recuperador × benchmark multi-hop e notícias (p < 0,001, bootstrap pareado).
- Métrica: recall@5 = fração dos golds no top-5, média por pergunta. k = 5 fixo; o número de golds (2–4) não é usado.

## 5. Análise dos autores
- **Atribuição do ganho:** à cadeia explícita com a entidade-ponte.
- **Ablação (Tabela 5, denso, recall@5 / F1):**

| Variante | MuSiQue | HotpotQA | 2Wiki |
|---|---|---|---|
| sem cadeia (SetR-ZS) | 58,5 / 29,9 | 90,0 / 64,0 | 74,7 / 44,1 |
| + cadeia | 61,6 / 32,2 | 93,1 / 66,1 | 78,2 / 46,6 |
| + aterramento | 62,1 / 33,3 | 93,3 / 66,1 | 78,4 / 47,1 |

- **Aterramento:** muda o top-5 em 7,7% das perguntas; ganha gold em 32 e perde em 11 de 3.000; +0,30 ponto agregado (+0,51 em MuSiQue) (§6, Tabela 11). Variar θ e o número de inserções move no máximo 1,2 ponto (Apêndice E).
- **Falhas:** no denso, 68% do gold que a cadeia perde está fora do top-50; do resíduo dentro do pool, 64% têm a ponte nunca nomeada na cadeia (§6). Em MuSiQue/PropRAG a cadeia nomeia ao menos uma ponte anotada em 65% das perguntas e todas em 41% (Apêndice E). Os autores concluem que **nomear a ponte é o gargalo**, não a busca no índice.
- **Alternativas testadas:** reordenar com cross-encoder após anexar as entidades previstas melhora o CE (57,5 → 61,7 em MuSiQue/PropRAG), mas fica 4,4–5,5 pontos abaixo do GBR (Apêndice E). Um laço no estilo IRCoT reduz o recall@5 em 0,7 (MuSiQue, n=300, Apêndice J).
- **LLM menor ou maior:** com Qwen 7B o ganho médio sobre a base é +5,9; GPT-4o (n=300, só cadeia) dá +11,2 em MuSiQue (Apêndice B).
- **Resposta:** F1 sobe menos que o recall porque o leitor é o segundo gargalo.

## 6. Limitações e trabalhos futuros dos autores
**§8:** um só par embedder–leitor; ganhos não testados com outros embedders; sonda em dois benchmarks e um cross-encoder; só inglês; F1/EM moderado; exige ponte que seja entidade nomeada (eventos sem nome, paráfrases e substantivos comuns ficam de fora); df absoluto pode precisar de corte relativo em escala web; SetR-ZS é reimplementação própria.

**Trabalho futuro (§8):** um só, re-recuperação usando a ponte como consulta, para o gold fora do pool (também §6 e Apêndice H).

## 7. Crítica (nossa)
- **A ablação decisiva não está no texto, e o repositório a contém (nossa análise).** `grounded_bridge_rerank.py` roda também um prompt simples, "A0": decompor em passos e selecionar a evidência de cada um, incluindo passagens-ponte, **sem escrever a entidade**. Recalculei A0 contra a cadeia (GB) com os arquivos publicados (denso, n=1.000, bootstrap pareado, 5.000 reamostras):

| Base | recall@5 A0 → GB | diferença [IC 95%] | suporte completo@5 A0 → GB | diferença [IC 95%] |
|---|---|---|---|---|
| MuSiQue | 60,7 → 61,6 | +0,9 [−0,2; +1,9] | 30,1 → 29,6 | −0,5 [−2,1; +1,1] |
| HotpotQA | 92,1 → 93,1 | +1,0 [+0,3; +1,7] | 85,5 → 87,1 | +1,6 [+0,3; +2,9] |
| 2Wiki | 77,5 → 78,2 | +0,6 [+0,1; +1,2] | 53,2 → 54,1 | +0,9 [−0,2; +2,0] |

  Os valores de GB coincidem com a linha "+ cadeia" da Tabela 5. A maior parte dos +3,1 a +3,5 pontos atribuídos à cadeia com entidade sobre o SetR-ZS aparece já com um prompt que só pede decomposição e pontes. Em MuSiQue o efeito de nomear a entidade não se distingue de zero, e o suporte completo do A0 (30,1) é igual ao do GBR inteiro (30,2, Tabela 16, outra rodada).
- **Baselines sem a informação de multi-hop:** o prompt do GBR explica a estrutura em cadeia; SetR-ZS e RankGPT não. bge-reranker-large não foi ajustado a multi-hop. Não há nenhum reranker supervisionado treinado em suportes do MuSiQue, nem seletor iterativo treinado (MDR, Beam Retrieval).
- **Sonda causal:** mostra que a ponte *oráculo* ajuda um cross-encoder que não a vê. Não mostra que uma ponte prevista baste. O controle usa nomes de outras perguntas, que não aparecem no pool do mesmo jeito.
- **Iscas:** o controle não testa passagens erradas que repetem a ponte certa. O estágio 2 pega a primeira passagem do pool com a entidade rara, sem verificar a relação; com iscas como as nossas, inseriria a isca sempre que ela viesse antes.
- **Aterramento quase irrelevante:** +0,3 ponto; θ=∞ dá praticamente o mesmo que θ=5 (Tabela 12), e θ=5 já admite 97–98% das entidades. A contribuição prática é o prompt.
- **Seleção de hiperparâmetros:** não há divisão de desenvolvimento descrita; a varredura do Apêndice E é nas perguntas de teste. Cada configuração tem uma rodada; os autores relatam ruído do vLLM de até ±0,4 ponto.
- **Comparabilidade com o nosso número:** não é comparável. Eles usam top-50 de um corpus de 11.656 passagens, k=5 fixo, LLM de 14B e recall@5 ou suporte completo@5. Nós usamos pool fechado de ~20, conjunto exato de 2–4 e MiniLM-L6. O suporte completo@5 (39,6) permite passagens sobrando; os nossos ~39% de conjunto exato são um critério mais duro, em outro recorte.

## 8. O que modificar no nosso cenário (propostas nossas; ganhos e horas são palpites)

### P1. Condicionar o salto seguinte na subpergunta, não só no nome (prioridade)
- **Muda:** usar `question_decomposition` das 1.000 perguntas de treino como supervisão. A cada passo o seletor recebe a subpergunta seguinte, com a ponte preenchida, em vez de só a pergunta e as passagens escolhidas. Na inferência, um gerador pequeno (por exemplo Flan-T5-base) a produz a partir da pergunta e das passagens já escolhidas.
- **Por que:** a sonda dá +20,4 pontos no último salto só com o nome (Tabela 2). O nosso problema são iscas que repetem o nome; o que as separa da evidência é a relação pedida, que a subpergunta carrega. O A0 acima sugere que decompor vale mais que nomear.
- **Ganho esperado (palpite):** teto com oráculo de +10 a +20 pontos de conjunto exato; realista de +3 a +8.
- **Custo (palpite):** oráculo 1–2 h de T4; com gerador treinado, 5–8 h.
- **Já feito:** decomposição supervisionada e recuperação iterativa têm muita literatura (IRCoT, Self-Ask, MDR; o artigo cita BridgeRAG, que condiciona na ponte prevista). DecompRC e recuperadores com subperguntas no MuSiQue: de memória, não verificado. A novidade possível é só o efeito sobre iscas em pool fechado.
- **Experimento que mata primeiro:** três braços de oráculo com o mesmo seletor: (a) atual, (b) + nome da ponte, (c) + subpergunta anotada, medidos nas perguntas com iscas e nas demais. Se (c) não passar (a) por ≥5 pontos nas com iscas, abandonar. Não é preciso treinar gerador antes.

### P2. Ponte explícita por extração, sem gerador
- **Muda:** cabeça de span no MiniLM que marca na passagem escolhida a resposta do salto (anotada no MuSiQue); o span é anexado à consulta do passo seguinte.
- **Por que:** sonda (54,2 → 74,6) e reordenação com entidades previstas (57,5 → 61,7, Apêndice E).
- **Ganho esperado (palpite):** +1 a +4 no geral; perto de 0 nas perguntas com iscas, porque elas repetem o nome.
- **Custo (palpite):** 2–3 h de T4.
- **Já feito:** leitura de span entre saltos é comum em QA multi-hop (de memória).
- **Mata primeiro:** o braço (b) de P1. Se o nome-oráculo não ganhar, P2 morre sem implementação.

### P3. LLM de uma chamada como comparador e teto, antes de qualquer destilação
- **Muda:** rodar o prompt de cadeia e o A0 (Qwen2.5-7B ou 14B-AWQ) nos nossos pools de ~20, medindo conjunto exato e o recorte com iscas. Só se o LLM superar o MiniLM com folga, usar as suas seleções como alvo de destilação em perguntas extras.
- **Por que:** 14B ganha +5 a +11 de recall@5 sobre a base no MuSiQue (Tabela 4). Mas o suporte completo é baixo (24,5 a 39,6), e o MuSiQue já tem rótulos ouro, o que enfraquece a destilação em relação a simplesmente treinar com mais perguntas.
- **Ganho esperado (palpite):** como método nosso, 0 a +3; como baseline, útil para a defesa.
- **Custo (palpite):** 1–3 h de T4 para a avaliação; destilação 10–20 h.
- **Já feito:** SetR e RankZephyr destilam seleção ou ordenação de LLMs.
- **Mata primeiro:** 200 perguntas de desenvolvimento. Se o conjunto exato do LLM não superar o do MiniLM iterativo, não destilar.
