# Ficha 06: S²LMR

## 1. Identificação
- **Título:** S²LMR: Supervised Sequential Long-Context Multi-Step Retriever
- **Autores:** Qiang Hu e Kaiyi Ji (University at Buffalo)
- **Ano e status:** 2026, preprint no arXiv (cs.LG), v1 de 21/11/2026. Nenhum venue indicado.
- **Link:** https://arxiv.org/abs/2611.28995 (lido em https://arxiv.org/html/2611.28995v1). Página: https://fujump.github.io/s2lmr_page/

## 2. O que foi lido e como
- HTML do arXiv extraído em texto e lido inteiro: seções 1 a 5, apêndices A a E, tabelas e algoritmo 1.
- Vistas como imagem: Figuras 3a, 3b, 3c e 2c (de onde saem os números por ponto abaixo). As Figuras 1, 2a, 2b e 4 a 9 não foram abertas; delas só o que está no texto e nas legendas.
- Código e checkpoints: a página diz "coming soon". **Nenhum detalhe de treino pôde ser conferido no código.**

## 3. Método
- **Entrada:** pergunta q e contexto dividido em N trechos. O estado no passo t é [q, trechos já escolhidos], concatenados **na ordem do documento** (não na de escolha).
- **Modelo:** um único encoder compartilhado (**bi-encoder**), mean pooling e norma L2; score = produto interno. Os trechos são codificados uma vez e guardados. Backbones: Contriever (BabiLong, RULER NIAH), **multilingual-e5-large** (HotpotQA, MuSiQue), gte-multilingual-base (RULER QA).
- **Três correções de treino:**
  1. **Negativos:** softmax sobre **todos** os trechos ainda não escolhidos do mesmo contexto; sem amostragem e sem negativos de outras perguntas.
  2. **Prefixo:** teacher forcing (prefixo de ouro). Um só positivo por passo, o próximo da cadeia; os ouros posteriores contam como negativos até a sua vez. Ordem da cadeia anotada (MuSiQue, BabiLong) ou ordem do documento (HotpotQA).
  3. **Posição:** RoPE no eixo dos trechos, só no embedding do candidato, relativo aos já escolhidos (posição = segmento k entre dois escolhidos × Δ + fração dentro do segmento). **Desligado em MuSiQue, HotpotQA e RULER**, porque ali a posição não informa nada.
- **Perda:** InfoNCE por passo, média nos K passos, τ=0,02; label smoothing 0,05 e regularizador de entropia 0,02 (Ap. C.5 e D).
- **MuSiQue:** 2.500 passos, lote 8, LR 1,5e-5, até 512 tokens por trecho (Tabela 16).
- **Inferência:** gulosa (argmax), um trecho por passo, T = K = número de apoios (conhecido).
- **Parada com K desconhecido** (Sec. 3.3): limiar no score, ou regressão logística sobre os scores (score, folga para o segundo, quedas, índice do passo), ajustada depois do treino.
- **Variantes:** perda independente de ordem (soft-min sobre as K! ordens se K≤3; 12 amostradas se K≥4); pseudo-rótulos gerados por LLM.
- **Custo:** BabiLong QA3 em 2,25 h numa A6000, contra 54,4 h do Q-RAG reproduzido e ~450 h do Beam Retriever (Tabela 4). O tempo de treino em MuSiQue não é dado.

## 4. Contribuição e resultados principais
Contribuição: um retriever supervisionado simples, com as três correções, que iguala ou supera o Q-RAG (RL) em contextos longos.

**MuSiQue, dev inteiro, fine-tuned (Tabelas 3 e 12).** Com K = |ouro|, o S²LMR devolve exatamente K passagens, então o Fact EM dele equivale a conjunto exato.

| Método | Fact F1 | Fact EM | Ans F1 | Ans EM |
|---|---|---|---|---|
| Q-RAG (checkpoint liberado) | 0,78 | 0,57 | 0,55 | 0,41 |
| Beam Retriever (número do artigo original) | **0,86** | **0,69** | 0,59 | 0,43 |
| S²LMR | 0,83 | 0,67 | 0,56 | 0,42 |

- Em MuSiQue o S²LMR **não** supera o Beam Retriever em nenhuma das quatro colunas.
- Fact EM do S²LMR é média de 2 sementes; as métricas de resposta são da semente 42, com leitor QwQ-32B.
- Protocolo do Q-RAG (até 4 passos, para quando achou todos os ouros, ou seja, **usa o rótulo**): S²LMR 0,77, Q-RAG 0,72 (Tabela 12). Aqui o Fact EM é "ouro ⊆ previsto" (Ap. E), não conjunto exato.

**K desconhecido, MuSiQue (Tabela 5; calibração 2-fold no dev):**

| Regra | Fact EM | nº de escolhas |
|---|---|---|
| K conhecido | 0,67 | 2,65 |
| T fixo 2 / 3 / 4 | 0,39 / 0,65 / 0,77 | 2 / 3 / 4 |
| Limiar no score | 0,63 | 2,60 |
| Parada aprendida | 0,65 | 2,70 |

O texto não diz se o Fact EM desta tabela é por inclusão ou exato. Pela definição do Ap. E é inclusão; então 0,65 **não** é conjunto exato quando o número de escolhas difere de K.

**Ordem:** perda independente de ordem 0,69 contra 0,67 com ordem fixa em MuSiQue; 0,90 contra 0,90 no HotpotQA (Sec. 4.5). Entre datasets (Tabela 6): HotpotQA→MuSiQue 0,60 contra 0,54; MuSiQue→HotpotQA 0,77 contra 0,76.

**Contexto longo:** BabiLong acima de 95% até 10M tokens, próximo do Q-RAG; RULER de recuperação com ~100% para ambos (Tabela 2).

## 5. Análise dos autores e ablações
Atribuem o atraso dos supervisionados a três desalinhamentos entre treino e inferência, não à falta de sinal supervisionado.

### Ablação leave-one-out (Tabela 14): **só BabiLong QA3**, K=3, Fact EM

| Variante | Fact EM | Perda ao remover a correção |
|---|---|---|
| Completo | 0,992 | — |
| Negativos do mesmo contexto → in-batch | 0,28 | **0,71** |
| Prefixo de ouro → prefixos expandidos por beam (B=2) | 0,948 | **0,04** |
| RoPE relativo → sem posição no eixo dos trechos | 0,106 | **0,89** |

As perdas não se somam (cada uma é medida com as outras duas presentes). Os autores chamam a posição de maior fonte de ganho.

### Detalhe de cada correção
**Negativos**
- Curva por fração de negativos in-batch (Fig. 3a): 0% → 0,99; 25% → 0,85; 50% → 0,75; 75% → 0,60; 100% → 0,28.
- Com Qwen3-Embedding-0.6B: 0,97 contra 0,36 (Ap. C.7). A lacuna persiste com backbone mais forte.
- Margem ouro menos distrator do mesmo contexto no passo 1: +0,06 sem treino, +0,09 com in-batch, +0,21 com mesmo contexto (Tabela 8).

**Escolhas ruidosas (prefixo)**
- Por comprimento (Fig. 3b), ouro contra beam: 0,989/0,948 em 2K; 0,978/0,950 em 40K; 0,970/0,920 em 150K. O texto diz que a lacuna cresce com o comprimento; na figura ela oscila (cerca de 0,03 a 0,05).
- Falha no passo 1 por tamanho do pool (Fig. 2c): com N=100, **beam 0,4% e prefixo de ouro 0,8%** (o beam é um pouco melhor); com 400 mil, 10% contra 3%.
- A Fig. 3b rotula o braço como "BR beam-joint"; a Tabela 14 o chama de "beam-expanded per-hop". Não fica claro se é exatamente a mesma perda.

**Posição** (Fig. 3c, treino em 2K)

| Esquema | 2K | 5K | 10K | 20K |
|---|---|---|---|---|
| Relativo ao histórico | 0,99 | 0,98 | 0,98 | 0,98 |
| RoPE absoluto | 0,69 | 0,45 | 0,01 | 0,00 |
| Sem posição | 0,11 | 0,11 | 0,11 | 0,11 |

Causa: no QA3, 70% dos próximos fatos estão a até 10% do contexto do anterior (Ap. C.3), e os distratores seguem o mesmo molde dos ouros. É uma propriedade dessa tarefa sintética.

## 6. Limitações admitidas e trabalhos futuros (dos autores)
Não há seção de limitações. O que admitem:
- O teacher forcing traz viés de exposição, que aceitam por ser menor que o ruído do beam em contexto longo (Ap. C.2).
- Com K desconhecido há troca entre recall e compacidade (Sec. 4.5).
- A posição não informa em RULER, HotpotQA e MuSiQue e por isso é desligada (Sec. 4.1).
- Números, código e checkpoints do Q-RAG não batem entre si (Ap. C.4).

Trabalho futuro (Sec. 5), o único: corpora heterogêneos, com evidência distribuída em várias fontes.

## 7. Crítica nossa
- **Nenhuma ablação em MuSiQue.** Lá a correção 3 está desligada e as correções 1 e 2 não são medidas. Os ganhos de 0,71 e 0,89 não se transferem para o nosso cenário.
- **A ablação de negativos parte de um controle muito fraco.** In-batch são ouros de outras perguntas. O nosso pool de 20 já é todo do mesmo contexto; o análogo nosso é "todos os não apoios contra aleatórios" (+5,4, descritivo).
- **Negativos do mesmo contexto não são contribuição nova:** o próprio artigo diz que o Beam Retriever já usa candidatos do mesmo exemplo (Issue 1).
- **A correção 2 é voltar ao teacher forcing**, e o ganho (0,04 no BabiLong) inverte de sinal no pool de 100 (Fig. 2c, só passo 1, diferença de 0,4 ponto).
- **Controles ausentes:** sementes e intervalos não informados na Tabela 14; nenhum braço com ouros posteriores mascarados em vez de negativos; nenhuma ablação da ordenação dos trechos do estado pela ordem do documento.
- **Comparação:** o número do Beam Retriever é copiado do artigo dele, com outro protocolo de seleção; só Q-RAG e S²LMR foram medidos com o mesmo script.
- **Inconsistência:** o Ap. C.5 diz que o desempenho degrada com α_LS ≥ 0,05, mas o padrão é 0,05.
- **Comparabilidade com o nosso:** a métrica com K=|ouro| é comparável em definição (conjunto exato). O resto não é: e5-large (bem maior que o MiniLM-L6 de 22,7M), cerca de 20 mil exemplos de treino (2.500 × 8) contra 1.000 perguntas, K conhecido, dev inteiro. Não dá para ler 0,67 como meta, nem compará-lo aos ~39% do nosso subconjunto com iscas.

## 8. O que modificar para ganhar no nosso cenário
Os ganhos esperados e os custos são **palpites**. Não fiz busca bibliográfica; "feito por outros" cobre só o que este artigo relata. Não conferi no nosso repositório qual perda e qual prefixo o seletor atual usa.

### P1. Softmax sobre o pool inteiro por passo, com um único alvo (o próximo da cadeia)
- **Muda:** perda listwise sobre as ~20 passagens restantes, no lugar de perda por par (se for o caso hoje); ouros posteriores entram como negativos.
- **Por que:** é a correção central do artigo, e o nosso +5,4 de "todos os negativos" aponta na mesma direção. Ataca as iscas: elas competem diretamente no softmax com o alvo, com peso proporcional à probabilidade que recebem.
- **Ganho (palpite):** 0 a +4 pontos de conjunto exato. Pode ser nulo: pôr iscas nos negativos já deu −1,4.
- **Custo (palpite):** 2 a 4 h de T4, com 3 sementes e 2 braços.
- **Já feito:** é o que o S²LMR faz, com bi-encoder (MuSiQue 0,67, sem ablação).
- **Teste que mata:** uma semente, mesmos negativos (todos) nos dois braços, só a perda muda, num dev separado. Se não passar de +1 ponto, largar.

### P2. Perda independente de ordem (soft-min sobre as ordens)
- **Muda:** L = −β log Σ_π exp(−L_π/β) sobre as ordens dos apoios (todas para K≤3, 12 para K=4).
- **Por que:** +2 pontos em MuSiQue (0,67 → 0,69) e +6 de HotpotQA para MuSiQue (Tabela 6). Evita forçar uma ordem quando há mais de um caminho válido, como em perguntas com ramos paralelos.
- **Ganho (palpite):** 0 a +2 pontos. Sozinho não é o "ganho forte" que precisamos.
- **Custo (palpite):** até 6 vezes mais passadas por pergunta de 3 passos; 3 a 6 h de T4.
- **Já feito:** é deste artigo (Sec. 3.3).
- **Teste que mata:** com o modelo atual, medir em quantas perguntas de treino uma ordem alternativa tem perda menor que a anotada. Se forem poucas (por exemplo, <10%), não há o que ganhar. Custa minutos.

### P3. Treinar com o treino inteiro do MuSiQue
- **Muda:** de 1.000 para ~20 mil perguntas, mesmo MiniLM-L6.
- **Por que:** o artigo treina com ~20 mil exemplos e chega a 0,67. Não há curva de dados no artigo, então o apoio é fraco, e a comparação mistura o tamanho do backbone.
- **Ganho (palpite):** +8 a +15 pontos de conjunto exato. É a única das três com chance de ganho forte, mas não é um método novo e muda o desenho do estudo.
- **Custo (palpite):** 3 a 8 h de T4 (3 sementes).
- **Já feito:** prática padrão nos métodos da Tabela 3.
- **Teste que mata:** curva com 1k, 2k e 4k perguntas, uma semente. Se de 1k a 4k subir menos de 3 pontos, o gargalo não são os dados.

### O que não vale copiar
- **RoPE de posição:** não há ordem de documento num pool fechado embaralhado; os próprios autores o desligam no MuSiQue.
- **Trocar o prefixo de treino esperando ganho:** em pool pequeno a evidência do artigo é nula ou levemente contrária (Fig. 2c).
- **Parada aprendida:** só serve se K for desconhecido na nossa avaliação; nesse caso é barata (regressão logística sobre os scores) e vale como componente.
