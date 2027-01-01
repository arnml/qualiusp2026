# Mapa dos trabalhos anteriores: seleção de evidências multi-salto

Estado em 2027-01-01. Pergunta do mapa: para cada trabalho, o que já foi testado, o que os autores admitem que falta, e por que usamos ou não.

## 0. Em um minuto

- **A ideia "uma passada + ligações baratas + escolha passo a passo" já existe.** O Evidence Graph Reranking (EGR, SSRN 7703822, set/nov 2026) soma nota de cross-encoder MiniLM, menção de título entre passagens e título na pergunta, e escolhe uma por vez. No MuSiQue: 19,33 → 27,00 de cobertura completa em 3 passagens (+7,67). Não podemos dizer que inventamos isso.
- **O que não achamos em nenhum trabalho:** essa receita comparada com um **cross-encoder iterativo treinado, de mesmo codificador**, em **conjunto exato**, por número de saltos e com estatística. Nos dados públicos do EGR só há notas independentes como comparação. O TitleBridge (arXiv 2612.45681) diz na seção VII que não compara com segunda passada densa nem com cross-encoder.
- **Nosso empate é exploratório:** +3,8 pontos [−0,9; 8,3] no total, mas 29,6 contra 38,5 em 4 saltos. Não é prova de equivalência. O TitleBridge também só ganha em 2 saltos.
- **A fórmula passo a passo também já existe** fora da área: Contextual Plackett-Luce (arXiv 2605.09112), termo individual + soma de pares, atributos calculados uma vez.
- **A árvore não tem apoio na literatura.** Três trabalhos apontam contra estrutura extra (seção 5).

## 1. Como foi lido (importante para citar)

| Nível | O que significa |
|---|---|
| **Íntegra (extrator)** | o texto inteiro passou por uma ferramenta que resume e responde; **não é leitura linha a linha**. Conferir todo número no PDF antes de pôr na tese |
| **Direta** | li o texto da própria página, nas partes indicadas |
| **Parcial** | o texto veio cortado |
| **Só resumo** | apenas o resumo |
| **Não lido** | sem acesso ou sem tempo |

"Não testou" e "ignorou" são **nosso julgamento**, marcados com **[nosso]**. "Sem seção de limitações" quer dizer que a leitura não encontrou uma.

## 2. Tabela geral

Uso: **BASE** = linha de base; **ADAPTA** = pegamos a ideia; **CITA** = contexto ou argumento; **NÃO** = não usamos.

### 2.1 Uma passada + ligações baratas (a questão da novidade)

| Trabalho | Ano | O que faz | Uso | Por quê |
|---|---|---|---|---|
| EGR (SSRN 7703822) | 2026 | nota do cross-encoder + menção de título + escolha em sequência, sem treino | **BASE obrigatória** | é o trabalho mais próximo; roda em CPU |
| TitleBridge (2612.45681) | 2026 | menções de título trazem o documento que falta | CITA | ganho só em 2 saltos; outro problema (recuperação aberta) |
| Title Anchors (2612.36692) | 2026 | separa o efeito de cada tipo de ligação | **ADAPTA** o desenho | melhor ablação de ligações que achamos |
| GBR (2612.06892) | 2026 | um LLM escreve a cadeia; entidades resgatam passagens | CITA | mostra por que nota independente perde a ponte |
| BridgeRAG (2604.03384) | 2026 | LLM julga candidato dado a ponte | CITA | condicionar na ponte não foi significativo no MuSiQue |
| Regime-Conditional (2604.09019) | 2026 | decide quando a ponte ajuda | CITA | a frase da relação importa, não só o nome |
| HopRetriever (2012.15534) | 2021 | usa o texto ao redor do link | **ADAPTA** | tirar a menção custa 16,34 pontos |
| HGN (1911.03631) | 2020 | ranqueador + título + hyperlink | CITA | no HotpotQA a ligação deu só +1,1 |
| IDRQA (2009.07465) | 2021 | atenção em grafo de entidades | CITA | nosso antepassado neural |
| OTT-QA, fusão antecipada (ICLR 2021) | 2021 | liga antes, recupera uma vez | CITA | já trocou iteração por ligação em tabela + texto |
| Bridge Reasoner (1909.07597) | 2019 | segue hyperlinks com leitor de trechos | CITA | origem da ideia |
| SPRIG (2602.23372), LinearRAG (2510.10114), HighwayRAG (2612.36907) | 2025-26 | passeio em grafo de entidades sem LLM | CITA | recuperação em corpus, não conjunto exato |
| HyperAddress (2610.35412), QueryFlow (2611.04625) | 2026 | hipergrafo ou grafo com consulta que evolui | CITA | vencem métodos com LLM, mas com índice caro ou treino grande |
| SAG2 (2610.22588) | 2026 | BM25 + modelo de decisão em até 3 rodadas | CITA | é iterativo, com modelo por API |

### 2.2 Iterativos e de caminho

| Trabalho | Ano | O que faz | Uso | Por quê |
|---|---|---|---|---|
| Beam Retrieval (2308.08973, NAACL 2024) | 2024 | cross-encoder relê pergunta + cadeia a cada salto | **BASE** (versão pequena) | é a régua iterativa |
| Path Retriever (1911.10470) | 2020 | codifica cada parágrafo **sem o histórico**; RNN leva o estado | **ADAPTA / BASE** | é "uma codificação + passo barato", já em 2019 |
| MDR (2009.12756) | 2021 | bi-codificador, nova consulta por salto | CITA | ordem de treino importa muito |
| FE2H (2205.11729), Smoothing R3 (2212.09512) | 2022-23 | 2 etapas: nota, depois par | CITA | medem o ganho da 2ª passada |
| S2G (2107.11823) | 2021 | atenção entre parágrafos + refino | CITA | grafo de entidades não ajudou |
| S²LMR (2611.28995) | 2026 | candidatos codificados uma vez; estado recodificado por salto | **BASE** se houver horas | vizinho mais próximo em custo |
| Qiu et al. (2610.40409) | 2026 | treina nos próprios erros | **ADAPTA** | plano se o erro em cascata dominar |
| DrKIT (2002.10640) | 2020 | segue menções dentro do índice | CITA | co-ocorrência lexical é o componente decisivo |
| IRCoT (2212.10509), EfficientRAG (2408.04259), SFR (2612.02064) | 2023-26 | iteração com LLM ou pequena | CITA | custo e cobertura |
| PromptRank (2205.12650) | 2023 | LLM dá nota a caminhos de hyperlinks | NÃO | caro por caminho; não vence os treinados |
| AIR (2005.01218) | 2020 | alinhamento lexical iterativo, sem treino | CITA | base lexical forte |

### 2.3 Uma passada e conjunto

| Trabalho | Ano | O que faz | Uso | Por quê |
|---|---|---|---|---|
| SAE (1911.00484) | 2020 | uma codificação por documento + atenção entre documentos | **BASE obrigatória** | 70,65 → 87,07 de EM só com a atenção |
| Quark (2004.06753) | 2020 | nota independente por frase | CITA | "independente basta" vale para o HotpotQA |
| HUG (2305.14237) | 2023 | probabilidade global do conjunto de documentos | CITA | normalização global já existe |
| Seleção gerativa de pares (EMNLP 2021) | 2021 | softmax sobre todos os pares | CITA | pares já têm probabilidade exata |
| Shao et al. (2004.03096) | 2020 | grafo × sem grafo | CITA | grafo some com ajuste fino |
| DFGN (1905.06933) | 2019 | seleção por limiar + grafo no leitor | NÃO | grafo é do leitor |
| Set-Encoder (2404.06912) | 2025 | atenção entre passagens invariante à ordem | CITA | sem ganho em relevância comum |
| SetR (2507.06838), OptiSet (2601.05027), DPS (2508.09497) | 2025-26 | LLM de 7-8B escolhe o conjunto | NÃO como base | tamanho incomparável; sem métrica de conjunto exato |
| SetCE / ParaSet (2607.05712) | 2026 | nota do conjunto inteiro, margem | **BASE** opcional | concorrente direto de "modelo de conjunto" |
| Contextual Plackett-Luce (2605.09112) | 2026 | individual + pares, passo a passo | **ADAPTA e cita** | mesma forma da nossa variante linear |
| Utilidade contextual (2512.06464) | 2025 | RoBERTa aprende utilidade de rastros de LLM | CITA | destilação parecida com a que pensamos |

### 2.4 Combinatória e árvores

| Trabalho | Ano | O que faz | Uso | Por quê |
|---|---|---|---|---|
| ARM (2501.18539, ACL 2025) | 2025 | programa inteiro: relevância + compatibilidade | CITA | busca exata com pares não é novidade |
| QUBO (2607.12334) | 2026 | otimização quadrática de conjunto | NÃO | versão completa perdeu de top-k simples |
| VERNIER (2611.40954) | 2026 | uma passada, seleção conjunta | CITA | a validação zerou o termo de pares |
| DPP multi-resposta (COLING 2022) | 2022 | determinante para diversidade | NÃO | empurra parecidos para longe; queremos ligar |
| ScalDPP (2604.03240) | 2026 | DPP com adaptador treinado | CITA | ganho em notícias, um só banco |
| DPP não simétrico (1905.12962) | 2019 | permite atração | BASE opcional | só se a árvore voltar |
| Diff-Explainer (TACL 2022) | 2022 | otimização diferenciável com sobreposição lexical | CITA | fatos curtos de ciência, 2 fatos |
| Koo et al. (D07-1015) | 2007 | teorema árvore-matriz | CITA | matemática pronta |
| Liu e Lapata (1705.09207), Ferracane et al. (1906.01472) | 2018-19 | árvore latente; depois, a crítica | CITA | árvores saem vazias |
| Petit e Corro (TACL 2023) | 2023 | arborescência sobre subconjunto | CITA | inferência NP-difícil em geral |
| MultiTree (1205.1671), NetInf (1006.0234) | 2010-12 | redes de difusão | NÃO | outro problema; só resumo / não lido |

## 3. A questão mais importante: iteração pode ser trocada por uma passada + ligações?

| Trabalho | Uma passada? | Ligações | Compara com iterativo? | Conjunto exato? | O que mostra |
|---|---|---|---|---|---|
| EGR | sim | título, fixas | **não** (nos dados públicos) | cobertura em k=3 | nota + título ganha da nota sozinha |
| TitleBridge | recuperação híbrida | título, fixas | não | cobertura em 10 | +13 pontos em 2 saltos (39,95 → 53,21); 3 saltos +0,53; 4 saltos −0,49 |
| Title Anchors | densa | entidade e título | não | todas em 5 | título +1,72 no MuSiQue; em notícias o método piora |
| LinearRAG | densa + grafo | entidades | IRCoT | não | 33,90 × 26,80 em resposta no MuSiQue |
| SetCE | propostas + cross-encoder | nenhuma | IRCoT | recall perfeito só como correlação | resposta média igual (25,93 × 25,70) com 0,42 s × 6,18 s de seleção |
| HyperAddress | 2 rodadas | hipergrafo por LLM | IRCoT 27B | todas em 5 | 84,0 × 75,8 |
| OTT-QA | sim, após ligar | BM25 + geração | iterativo próprio | não | 52,4 × 27,2 de acerto em 4K; outro tipo de dado |
| Path Retriever | codificação por parágrafo sem histórico | hyperlink | sem recorrência | EM de parágrafo | tirar o passo recorrente: F1 72,4 → 52,5 |
| SAE | sim + atenção | aprendidas | não | EM em 2 | 70,65 → 91,40 no HotpotQA |

**Leitura honesta [nosso]:**

1. "Ligação barata ajuda nota independente" → **já demonstrado**, inclusive no MuSiQue com MiniLM.
2. "Uma passada + ligações alcança **LLM iterativo**" → **já demonstrado** em recuperação e resposta.
3. "Uma passada + ligações alcança **cross-encoder iterativo treinado, mesmo codificador, conjunto exato**" → **não achamos**. É o espaço que sobra, e o nosso teste ainda não o prova.
4. Evidência contra: no FE2H, trocar a 2ª etapa por top-2 leva EM de 95,53 para 89,10. No MuSiQue, o Beam Retrieval chega a 79,31 contra 30,37 do seletor Select+Answer (codificadores e treinos diferentes, então não isola a iteração).

**Frase que aguenta a banca:** "Trabalhos de 2026 mostram que menções de título melhoram notas independentes. Nós perguntamos outra coisa: quanto do ganho de um seletor iterativo treinado é explicado por essas ligações, e em que número de saltos isso para de valer."

**Cuidado de data:** EGR, TitleBridge e Title Anchors são de setembro a dezembro de 2026. São quase simultâneos, mas são anteriores a nós. Citar e comparar.

## 4. Blocos por trabalho

### EGR: Evidence Graph Reranking (SSRN 7703822)
- **Lido:** resumo; no navegador, a página do repositório, o arquivo de metodologia (inteiro) e o artigo de divulgação do autor. **O PDF não abriu**: o SSRN bloqueou o navegador. A metodologia confirma normalização mín-máx por pergunta e pesos vindos de desenvolvimento anterior. Nenhum dos dois textos menciona seletor iterativo.
- **Faz:** `0,4 × nota normalizada + 0,5 × menção do título por uma passagem já escolhida + 0,2 × título na pergunta`. Coeficientes fixos. Nota do MiniLM-L6 treinado em MS MARCO, sem ajuste na tarefa.
- **Já testou:** cobertura completa em 3 passagens. HotpotQA 60,83 → 80,50; 2Wiki 44,50 → 70,17; HoVer 57,00 → 72,67; MuSiQue 19,33 → 27,00 (300 perguntas, ~20 candidatos); MultiHop-RAG e QASC: zero ganho. Intervalos publicados só para HotpotQA [16,17; 23,33] e 2Wiki [22,17; 29,33].
- **Limitações declaradas** (metodologia, "Interpretation and limitations"): depende de referências explícitas a títulos; resultados em Wikipédia "may overstate transfer to unstructured corpora"; sem garantia de aproximação; não mede resposta.
- **Não testou [nosso]:** iterativo; codificador ajustado; pesos aprendidos; conjunto exato; resultado por salto; intervalo no MuSiQue; outras ligações além de título. Com k=3, perguntas de 4 saltos nunca podem acertar.
- **Uso:** base obrigatória, com a fórmula exata. Nossa regra simples (nota + t × título) **não** é igual, e perdeu do iterativo por 7,3 e 11,4 pontos; não serve de substituta do EGR.

### TitleBridge (arXiv 2612.45681)
- **Lido:** **direta**: resumo, introdução, método, parte das tabelas, trechos de resultados, seção VII e conclusão. Não li a seção V inteira nem o apêndice.
- **Faz:** lê as 3 primeiras passagens de um recuperador híbrido, procura títulos, traz páginas novas e reserva 2 das 10 vagas.
- **Já testou:** 2.363 perguntas do MuSiQue: +5,80 pontos [3,86; 8,07] em documentos completos no top 10. Por salto: o ganho está em 2; 3 saltos +0,53; 4 saltos −0,49. 2,63 ms de mediana. Usa intervalo por grupos de subperguntas, como nós.
- **Limitações declaradas** (VII e VIII): não mede resposta; não compara com segunda passada densa nem cross-encoder; não se estende a 3 ou 4 saltos; só Wikipédia em inglês.
- **Não testou [nosso]:** se ligações aprendidas ou vários passos resolvem 3-4 saltos. Nós fazemos vários passos e ainda perdemos em 4.
- **Uso:** citar como evidência independente do nosso ponto fraco.

### Title Anchors Help, Co-occurrence Edges Do Not (arXiv 2612.36692)
- **Lido:** **direta**, quase inteiro (pulei parte do método).
- **Faz:** passeio em grafo passagem–entidade; liga e desliga cada componente, com plano fixado antes do teste.
- **Já testou:** 3.000 perguntas novas. Passeio: +10,08 de Recall@5 [9,23; 10,92]; no MuSiQue +6,07. Título sozinho: +4,27 na média, **só +1,72 [0,98; 2,46] no MuSiQue**. Ligações entidade–entidade: −0,16, e nenhuma de 24 variantes ajudou. Em notícias: −3,32.
- **Limitações declaradas** (seção 10): títulos precisam ser nomes de entidades; 376 títulos repetidos no MuSiQue; corpus montado só com parágrafos das perguntas; sensível ao número de sementes.
- **Não testou [nosso]:** cross-encoder; seleção entre 20; número de saltos.
- **Uso:** copiar o desenho de ablação e o teste fora da Wikipédia. Nosso resultado **sem** título (diferença para o iterativo de −2,7 [−8,3; 3,2] e +1,7 [−4,0; 7,2]) conversa com isso: no MuSiQue o título é só parte do sinal.

### GBR: Reranking Misses the Bridge (arXiv 2612.06892)
- **Lido:** íntegra (extrator).
- **Já testou:** dar a ponte certa ao cross-encoder leva o acerto do último salto de 54,2% para 74,6% no MuSiQue; uma entidade de controle dá 51,3%. bge-reranker ficou abaixo de não reranquear em 10 de 16 casos. Um laço estilo IRCoT **piorou** o recall@5 em 0,7.
- **Limitações declaradas** (seção 8): uma só combinação de codificador e leitor; fora do alcance pontes sem nome próprio; uma chamada de LLM por pergunta.
- **Não testou [nosso]:** cross-encoder ajustado na tarefa; conjunto exato de tamanho k.
- **Uso:** melhor justificativa para o problema; adaptar o controle "entidade errada".

### BridgeRAG (arXiv 2604.03384) e Regime-Conditional (arXiv 2604.09019)
- **Lidos:** íntegra (extrator).
- **Já testaram:** BridgeRAG: condicionar o juiz na ponte dá +0,53 no MuSiQue, **não significativo** (p = 0,21); quase todo o ganho é do juiz LLM. Regime: retirar a **frase da relação** derruba 8,6 a 14,1 pontos; em comparação, a pergunta sozinha basta.
- **Limitações declaradas:** BridgeRAG (§9): ponte errada "can actively harm second-hop ranking". Regime: teoria só para dois saltos.
- **Uso:** citar. Sugerem ligação por **frase que contém a menção**, não só "título aparece ou não".

### HopRetriever (arXiv 2012.15534)
- **Lido:** quase íntegra (extrator; faltou o fim das referências).
- **Já testou:** todos os documentos certos no top 1: 82,54 contra 73,91 do Path Retriever. Sem o texto da menção: 66,20 (−16,34).
- **Limitações declaradas:** sem seção própria.
- **Não testou [nosso]:** MuSiQue, mais de 2 saltos reais, texto sem hyperlink.
- **Uso:** adaptar: atributo da ligação = contexto da menção.

### HGN (arXiv 1911.03631) e IDRQA (arXiv 2009.07465)
- **Lidos:** íntegra (extrator).
- **Já testaram:** HGN: top-2 do ranqueador 93,43 → título + hyperlink 94,53 no HotpotQA. IDRQA: sem reranqueamento por grafo, EM de parágrafo cai de 73,8 para 62,6; sem iteração, cai para 65,2.
- **Limitações declaradas:** HGN: dois saltos, treino conjunto com o recuperador fica para depois. IDRQA: resultados de apoio abaixo do estado da arte; EM de 22,0 nas perguntas de 4 passos.
- **Leitura [nosso]:** com ranqueador forte e poucos candidatos o ganho das ligações encolhe. No IDRQA grafo **e** iteração somam: testar "iterativo + ligações".
- **Uso:** citar.

### Beam Retrieval (arXiv 2308.08973, NAACL 2024)
- **Lido:** íntegra (extrator).
- **Já testou:** EM de evidência no MuSiQue: 77,37 (feixe 1) e 79,31 (feixe 2), DeBERTa-large; na versão base 74,18 a 75,47, e **feixe 3 ou 4 piora**. HotpotQA 97,52. Tempo no HotpotQA: 124,64 ms (feixe 1), 196,35 ms (feixe 2).
- **Limitações declaradas:** custo de treino cresce com o feixe; "struggles with being independently applied to open-domain settings".
- **Não testou [nosso]:** resultado por número de saltos; a mesma rede sem iteração; codificadores pequenos; variância. O artigo fala em limiar de parada; nota anterior do projeto diz que o código de teste usa o número certo de saltos. **Conferir.**
- **Uso:** base iterativa reimplementada no nosso tamanho. Não comparar nossos números com 79,31.

### Path Retriever (arXiv 1911.10470)
- **Lido:** íntegra da v1 (extrator).
- **Faz:** BERT codifica pergunta + parágrafo **sem** os anteriores; a RNN carrega o histórico; feixe 8; símbolo de parada.
- **Já testou (F1/EM):** completo 72,4/59,5; sem recorrência 52,5/42,1; sem feixe 68,7/56,2; sem negativas de link 64,1/52,6; ligação por entidades no lugar de hyperlink 70,1/57,3; comprimento adaptativo melhor que qualquer fixo.
- **Limitações declaradas:** treino em duas etapas; depende do TF-IDF inicial.
- **Não testou [nosso]:** trocar a RNN por um termo de pares sem treino; comparar com reler o texto a cada salto.
- **Uso:** **citar como antepassado direto.** "Codificar uma vez e escolher por passos" é de 2019. Também justifica negativas ligadas e parada aprendida.

### MDR (arXiv 2009.12756)
- **Lido:** íntegra (extrator).
- **Já testou (R@2):** completo 65,9; sem codificador compartilhado 59,9; sem banco de memória 63,7; **sem ordem das passagens 17,6**.
- **Limitações declaradas:** fixado em dois saltos; erros por falta de casamento exato de palavras.
- **Uso:** citar. A ablação de ordem parece contradizer nosso treino sem ordem, mas é em recuperação densa aberta. O S²LMR mostra o contrário entre poucos candidatos (0,69 sem ordem × 0,67 com ordem). **Precisa de ablação nossa.**

### S²LMR (arXiv 2611.28995)
- **Lido:** íntegra (extrator).
- **Já testou:** EM de evidência no MuSiQue: 0,67 contra 0,69 do Beam Retriever; HotpotQA 0,90 contra 0,94. Parada aprendida 0,65 contra 0,67 com k conhecido. Sem ordem: 0,69. Negativas do próprio contexto são decisivas (0,99 → 0,28 sem elas, no BabiLong). Trocar teacher forcing por feixe não ajudou (0,992 × 0,948).
- **Limitações declaradas:** sem seção; trabalho futuro: coleções heterogêneas.
- **Não testou [nosso]:** por salto; cross-encoder; ligações; conjunto exato com excesso penalizado (a métrica aceita passagens extras).
- **Uso:** base se houver horas; responde "e se k não for dado?".

### Qiu et al. (arXiv 2610.40409)
- **Lido:** íntegra (extrator).
- **Já testou:** C@5 no MuSiQue 49,3 (5 sementes). Treino só com histórico certo 44,6 → 50,5 (uma semente). Depois de um erro: 25,0% → 35,8%. Em 4 saltos: **6,1**, todos abaixo de 7. Sem cadeia: 18,9.
- **Limitações declaradas:** sem seção; ablações com uma semente.
- **Discorda do S²LMR** sobre treinar com os próprios erros. Cenários diferentes (corpus aberto × contexto dado).
- **Uso:** adaptar só se o diagnóstico mostrar erro em cascata.

### FE2H (arXiv 2205.11729), S2G (arXiv 2107.11823), Smoothing R3 (arXiv 2212.09512)
- **Lidos:** íntegra (extrator).
- **Já testaram (HotpotQA, EM):** FE2H 2 etapas 95,53 × 1 etapa 89,10. S2G: uma etapa grande 93,81 × cascata 95,77; **grafo de entidades não deu ganho**. R3: 96,50; com suavização 96,85.
- **Limitações declaradas:** sem seções próprias; S2G admite custo extra e erros de recuperação.
- **Não testaram [nosso]:** MuSiQue ou mais de dois saltos; ligações no lugar da 2ª etapa.
- **Uso:** citar: a melhor medida publicada do que a 2ª passada vale com o mesmo codificador (+6,4 no HotpotQA).

### DrKIT (arXiv 2002.10640)
- **Lido:** íntegra (extrator).
- **Já testou:** sem a matriz de co-ocorrência TF-IDF, 3 saltos cai de 0,876 para 0,488. HotpotQA: 42,88 de F1 conjunto em 1,3 s contra 61,18 do Path Retriever em 133,2 s.
- **Limitações declaradas:** em 17 de 100 acertos o modelo respondeu em um salto só; redundância baixa é suposição.
- **Uso:** citar: troca clara entre custo e acerto, desde 2020.

### IRCoT (arXiv 2212.10509), EfficientRAG (arXiv 2408.04259), SFR (arXiv 2612.02064)
- **Lidos:** íntegra (extrator).
- **Já testaram:** IRCoT: +3,5 (Flan-T5) e +12,5 (GPT-3) de recall no MuSiQue contra uma busca. EfficientRAG: 3,62 s contra 9,68 s do iterativo com LLM, mas recall menor (49,51). SFR: uma busca extra; MuSiQue 43,55 contra 46,13 do Search-R1, 28 a 42 ms contra 2,4 a 2,7 s.
- **Limitações declaradas:** IRCoT: uma chamada de LLM por frase. SFR: "a single supplemental pass cannot chain multiple missing intermediate hops at once".
- **Uso:** citar em custo. Não são base: outro tamanho e outra tarefa.

### SAE (arXiv 1911.00484)
- **Lido:** íntegra (extrator); material suplementar não visto.
- **Faz:** BERT por documento, **atenção entre os vetores dos documentos**, perda por pares.
- **Já testou (EM, HotpotQA, BERT-base):** independente 70,65; + atenção 87,07; + perda por pares 89,76; + peso para quem tem a resposta 91,40.
- **Limitações declaradas:** sem seção; mais fraco em perguntas de ponte.
- **Não testou [nosso]:** no artigo, mais de dois saltos. Uma versão no MuSiQue aparece na tabela do HUG (F1 de frase 75,2), sem EM de conjunto.
- **Uso:** **base obrigatória.** Sem ela a banca pergunta: "por que ligações lexicais e não uma camada de atenção aprendida?" Custa quase nada além da passada única.

### Quark (arXiv 2004.06753) e Shao et al. (arXiv 2004.03096)
- **Lidos:** íntegra (extrator).
- **Já testaram:** Quark: nota independente chega perto dos grafos (F1 de apoio 86,97 × 87,38 do HGN) e diz que achar as frases no HotpotQA "is itself not a multi-hop problem". Shao: com ajuste fino, com grafo 45,91 e sem 45,98; congelado, o grafo ajuda ~4 pontos.
- **Limitações declaradas:** sem seção; só HotpotQA.
- **Não testaram [nosso]:** MuSiQue; **seleção** com e sem grafo (Shao só mede o leitor).
- **Uso:** citar. Motivo para o MuSiQue ser a base principal. Alerta: a vantagem das ligações pode sumir com codificador maior ou mais ajustado → testar por tamanho.

### HUG (arXiv 2305.14237) e seleção gerativa de pares (EMNLP 2021)
- **Lidos:** íntegra (extrator).
- **Já testaram:** HUG: probabilidade global de conjuntos, sem rótulo de evidência; modelar junto × independente em perguntas de ponte 71,0 × 55,2; MuSiQue 44,4 × 75,2 do SAE supervisionado. Pares: softmax exato sobre pares; 97,5 no HotpotQA.
- **Limitações declaradas:** HUG sem seção. Pares: custo quadrático; a história gerativa pode não valer além de dois contextos.
- **Uso:** citar. "Normalização exata sobre conjuntos" sozinha **não** é contribuição.

### Contextual Plackett-Luce (arXiv 2605.09112)
- **Lido:** íntegra (extrator).
- **Faz:** nota do próximo = termo individual + soma dos termos com os já escolhidos; atributos calculados uma vez; treino com prefixos sorteados e alvo sem ordem; símbolo de fim.
- **Já testou:** trajetórias de carro e subconjuntos do CIFAR-100. Perde um pouco de um modelo autorregressivo no segundo (0,853 × 0,875), sendo mais rápido.
- **Limitações declaradas** (seção 6): pode faltar estrutura de ordem maior; não representa incerteza; matriz densa.
- **Não testou [nosso]:** texto, evidência, ablação do termo de pares.
- **Diferença para nós (conferida no código):** nossa `chain_linear` tem a mesma forma de nota. A `chain_tree`, usada no teste neural, soma **exponenciais** e soma exatamente sobre todas as ordens, com decodificação exata. É uma variante, não uma classe nova.
- **Uso:** citar como origem da forma; comparar as duas perdas.

### SetCE / ParaSet (arXiv 2607.05712)
- **Lido:** íntegra (extrator).
- **Já testou:** SetCE ganha de ListCE nos seis casos, mas sozinho **não** ganha sempre do cross-encoder comum; só com propostas + união. EM de resposta no MuSiQue: 5,4 → 6,0 e 10,7 → 13,7. Recall perfeito é o que mais acompanha a resposta (0,761).
- **Limitações declaradas:** sem seção; nota que conjuntos úteis do MuSiQue ficam "more dispersed"; SetR é reimplementação.
- **Não testou [nosso]:** termo de ligação; conjunto exato; sementes; ablação da perda fina.
- **Uso:** base opcional; apoia medir cobertura completa.

### Set-Encoder (arXiv 2404.06912)
- **Lido:** íntegra (extrator).
- **Já testou:** interação entre passagens **não** ajuda em relevância comum; ajuda em novidade, e só com perda que obriga a usá-la.
- **Limitações declaradas:** sem seção; uma explicação fica como hipótese.
- **Não testou [nosso]:** multi-salto.
- **Uso:** citar: dar a capacidade não garante que o modelo a use.

### SetR (arXiv 2507.06838), OptiSet (arXiv 2601.05027), DPS (arXiv 2508.09497)
- **Lidos:** íntegra (extrator).
- **Já testaram:** LLM de 7-8B em uma chamada; ganhos pequenos em resposta (MuSiQue, EM: SetR 10,79 × 9,43; OptiSet 10,84 × 10,76).
- **Limitações declaradas:** SetR: depende da recuperação anterior. OptiSet: limitado pelo contexto. DPS: cadeia de raciocínio não modelada.
- **Não testaram [nosso]:** conjunto exato; significância; modelos pequenos.
- **Uso:** não são base treinada. **Motivo de evidência, não de GPU:** nenhum mede o que medimos e os ganhos publicados são de cerca de um ponto.

### ARM (arXiv 2501.18539), QUBO (arXiv 2607.12334), VERNIER (arXiv 2611.40954)
- **Lidos:** ARM e QUBO íntegra (extrator); VERNIER parcial (faltou o fim do apêndice).
- **Já testaram:** ARM: compatibilidade entre objetos dá +3,42 de recall e +8,96 de recall perfeito. QUBO: completo 0,7585 de F1 contra 0,7718 do top-k por relevância (100 exemplos). VERNIER: testou termo de pares e **a validação escolheu peso zero**; sem a camada bidirecional perde 2,10.
- **Limitações declaradas:** ARM: só modelos abertos. VERNIER: teto das 32 candidatas; objetivo aditivo. QUBO: sem seção.
- **Uso:** citar. Termo de pares **fixo ou de semelhança** pode não ajudar; o nosso é de ligação dirigida. No próprio projeto a soma de pares ficou 9,9 pontos abaixo do passo a passo.

### DPPs: COLING 2022 (arXiv 2211.16029), ScalDPP (arXiv 2604.03240), não simétrico (arXiv 1905.12962)
- **Lidos:** íntegra (extrator); ScalDPP com um corte no texto.
- **Já testaram:** diversidade ajuda quando há várias respostas (53,5 × 45,2). ScalDPP: NDCG@10 0,459 → 0,490 em notícias. Não simétrico: atração e repulsão no mesmo núcleo; ganho em cestas de compra.
- **Limitações declaradas:** ScalDPP: soma cresce de forma combinatória. Não simétrico: garantias de consistência em aberto.
- **Uso:** DPP simétrico fora por **teoria** (só repele). Não simétrico só como controle da árvore.

### Árvores: Koo 2007 (D07-1015), Liu e Lapata (arXiv 1705.09207), Ferracane (arXiv 1906.01472), Petit e Corro (TACL 2023)
- **Lidos:** íntegra (extrator), menos Liu e Lapata (parcial).
- **Já testaram:** Koo: normalização global 79,71, margem 79,82, perceptron 79,05: **normalizar não ganhou da margem**. Liu e Lapata: árvore × atenção simples quase igual. Ferracane, com 4 sementes: efeito pequeno ou negativo em 4 de 5 bases; maioria das árvores "vacuous".
- **Limitações declaradas:** Koo: 2ª ordem intratável. Petit e Corro: inferência NP-difícil, função de partição só aproximada, lenta.
- **Uso:** citar. A árvore fica como **ablação**, não como tese. Nosso teste concorda: árvore − passo a passo = −2,9 [−5,4; −0,4].

### Diff-Explainer (TACL 2022) e AIR (arXiv 2005.01218)
- **Lidos:** íntegra (extrator).
- **Já testaram:** Diff-Explainer: pesos aprendidos sobre relevância + sobreposição, +8,91 pontos contra a versão não treinada. AIR: lexical sem treino, 64,2 de F1 contra 62,3 do RoBERTa supervisionado no MultiRC.
- **Limitações declaradas:** Diff-Explainer: se distrai com sobreposição de palavras; perde com poucos fatos.
- **Uso:** citar: aprender os pesos ajuda; base lexical tem de ser forte.

## 5. Nossas escolhas: têm apoio?

| Escolha | Apoio | Situação |
|---|---|---|
| MuSiQue como base principal | Quark e Shao mostram que o HotpotQA quase dispensa multi-salto; no MuSiQue a pontuação sem raciocínio conectado é bem menor (37,8 × 68,8) | **justificada** |
| Ligação por título | EGR, Title Anchors, TitleBridge | **justificada**, só em texto com título de entidade |
| Ligação dirigida | HopRetriever, Regime-Conditional | **parcial** |
| Negativas do mesmo contexto | S²LMR, Path Retriever | **justificada** |
| Feixe pequeno | Beam Retrieval: 3 e 4 pioram | **justificada** |
| Medir cobertura completa | SetCE: é o que mais acompanha a resposta | **justificada**; conjunto exato é mais rígido |
| Treinar sem ordem | S²LMR a favor; MDR contra | **em aberto** |
| Normalização exata sobre conjuntos | Koo: empate com margem | **sem apoio** |
| Árvore | Ferracane, Shao e S2G vão contra | **sem apoio**; rebaixar |
| Número de evidências dado | nenhum justifica; parada aprendida custa ~2 pontos no S²LMR | **sem apoio**; relatar também k desconhecido |
| Codificadores de 4 a 110M | nenhum mede iteração × tamanho no MuSiQue | **sem apoio**; pode virar contribuição |
| Ficar em 20 candidatos | padrão do MuSiQue | aceitável, mas não fala de recuperação aberta |

## 6. Consequências para o desenho

1. **Braços mínimos:** independente; EGR exato; atenção estilo SAE; passo a passo com ligações; iterativo; **iterativo + as mesmas ligações**. Sem o último, as ligações são uma vantagem dada só a um lado.
2. **Teste de não inferioridade** com margem fixada antes. Intervalo que inclui zero não prova igualdade.
3. **Relatar 2, 3 e 4 saltos.** Em 4 saltos perdemos hoje, e o TitleBridge também não ganha.
4. **Dois cortes de ligação:** sem título, e em base sem título de entidade (o MultiHop-RAG zerou o ganho do EGR e inverteu o do Title Anchors).
5. **Variar o tamanho do codificador.** A literatura sugere que estrutura perde valor com modelos mais fortes.
6. **Contar tudo no custo:** ligações são quase grátis, mas a passada do cross-encoder não é.

## 7. Destilação: iterativo → uma passada

Não achamos trabalho que destile um **cross-encoder iterativo multi-salto** em um seletor de uma passada (buscas curtas; não é prova de ausência). O mais próximo:

- **Utilidade contextual (arXiv 2512.06464):** RoBERTa aprende de rastros de LLM e dá nota independente. Os autores **não** isolam o ganho do contexto.
- **Per-Query Gating (arXiv 2609.22880):** destila um LLM como opção barata; o aluno "inherits the reranker's errors and cannot exceed it".
- **SFR (arXiv 2612.02064):** destila um BERT em TinyBERT para escolher frases, mas mantém uma segunda busca.

**Limite teórico [nosso]:** um aluno que dá nota independente não vê as outras passagens. Ele só aprende o que dá para adivinhar da pergunta e da própria passagem.

## 8. O que ficou sem ler

- **EGR, PDF:** SSRN bloqueou. Confirmar lá se há ablação ou comparação iterativa; é a maior pendência.
- **MAG (arXiv 2612.37124):** limite do serviço de leitura em todas as tentativas; uma nota anterior do projeto diz que as tabelas de ponte foram vistas.
- **HighwayRAG (arXiv 2612.36907):** só resumo.
- **SAG2, G-RAG (arXiv 2405.18414), Liu e Lapata, VERNIER:** parciais.
- **MultiTree:** só resumo. **NetInf, ROCC, TPR, PRover, U-RAG, CROG, PathFinder (2512.05336), Calibrated Fusion (2603.28886), SHREK (2611.35414), BRIDGE (citado pelo Title Anchors):** não lidos.
- **Baleen (arXiv 2101.00436):** não relido; consta como lido em nota anterior.
- Trabalhos sobre atalhos e vieses: em `atalhos_e_hipoteses.md`.
- A busca não é exaustiva. "Não achamos" não é "não existe".
