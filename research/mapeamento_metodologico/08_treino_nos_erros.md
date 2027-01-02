# 08. Treino nos erros: Recursive Dense Retrieval e Qiu et al.

## Antes das fichas: o que vale para o nosso cenário (nossa análise)

- **Os dois "treinos no erro" não são a mesma coisa.** Qiu usa os erros do próprio modelo, renovados a cada época. O RDR **injeta** uma observação enganosa construída nos dados; não são escolhas do modelo, e o artigo **não faz ablação** desse componente no treino.
- **Com conjunto exato e k conhecido, recuperar depois de errar não vale nada:** na escolha gulosa com k passos, um passo errado já perde o conjunto. O ganho de Qiu aparece em C@5 com 4 passos (há picks sobrando em perguntas de 2 e 3 saltos). Nos estados limpos, o ganho dele é pequeno (67,0 → 69,0).
- Para nós, o espaço só existe com picks extras (k+1, recall@5). Do nosso repositório: exp33 mediu 4,6 pontos de espaço após erro no 1º pick (abaixo da marca de 5) e 14,9 após erro posterior (segunda olhada, não cega, teto); exp34 recuperou 4,2 sem treino, com o pick errado apontado pelo rótulo.

---

## Ficha A: Recursive Dense Retrieval (RDR)

### 1. Identificação
- *Recursive Dense Retrieval*. Justus-Jonas Erker, Indraneil Paul, Nishchay Yadav, Nils Reimers, Goran Glavaš, Iryna Gurevych. 2026.
- Preprint arXiv 2612.18472, v1 de 11/12/2026 (única). https://arxiv.org/abs/2612.18472

### 2. O que foi lido e como
- HTML v1 inteiro (corpo e apêndices A a J), pelo navegador, como texto. Figuras não vistas.
- Código (github.com/UKPLab/RecursiveDenseRetrieval): lista de arquivos, e busca por trechos no README de treino, no `train_rdr.py` e em `instructions.py` (não li o treinador inteiro).
- O código **não inclui a construção dos dados**, e o visualizador de dados diz que os exemplos só saem junto com os dados. Por isso não vi como um exemplo de recuperação é escrito.

### 3. Método
- **Entrada:** instrução + pergunta + documentos já observados, em texto. **Saída:** um vetor de consulta; documentos têm vetores fixos; pontuação por cosseno.
- **Modelo:** Qwen3-Embedding-8B, ajuste completo.
- **Dados (RRW):** 4.749.724 amostras; 42,72% multi-salto; 43% com documentos no contexto; **21,97% (1,04 milhão) de "recuperação"**: insere uma observação enganosa (negativo difícil ou documento fora de contexto) e mantém o alvo.
- **Perda:** InfoNCE, τ=0,02; 1 negativo difícil por amostra + negativos do lote entre GPUs; lote 2.048; 1 época (2.319 passos), 32 A100.
- **Inferência:** árvore com H=4 níveis e ramificação b=3 (até 40 estados); cada estado faz softmax (τ=0,05) sobre seus 200 melhores; média dentro do nível e entre níveis (Eq. 1). Opcional: "visão de recuperação" (mesmos estados, instrução que chama a última observação de incorreta, seja ela ou não), fundida por z-score; e "Assembly" (seleção condicionada ao conjunto).
- **Custo no MuSiQue:** 1,02 s/pergunta (H=4, b=3); 0,36 s (H=3); cadeia de 4 estados 0,15 s.

### 4. Contribuição e resultados
Métrica: Recall@5/@10 sobre apoios, **k não informado ao modelo**, corpus de 11.656 passagens, 1.000 perguntas de validação do MuSiQue.

| MuSiQue (Tab. 1) | R@5 | R@10 |
|---|---|---|
| Qwen3-8B, um passo | 63,16 | 72,08 |
| Qwen3-8B, mesma árvore | 62,68 | 75,51 |
| GRITHopper-7B, procedimento próprio | 78,55 | 86,87 |
| GRITHopper-7B com a árvore e a leitura do RDR (Tab. 13) | 80,06 | 88,31 |
| RDR, um passo | 58,51 | 65,99 |
| **RDR(4,3)** | **80,14** | 87,41 |
| + visão de recuperação | 81,45 | 87,56 |
| Cadeia única + leitura global (Tab. 18) | 80,72 | — |

Por número de apoios (Tab. 23, leitura global): 89,00 / 79,01 / 54,67 (2/3/4; n=518/316/166).

### 5. Análise dos autores e ablações
- Atribuem o ganho ao **operador de atualização aprendido** (a mesma árvore quase não ajuda o Qwen3 cru) e à **leitura global** (pontuar cada candidato com todos os estados).
- Leitura, média de 4 bases multi-salto (Tab. 3b): cadeia/último estado 32,19 → cadeia/leitura global 53,91; feixe/produto de caminho 42,77 → feixe/global 53,88; árvore/caminho 52,69 → árvore/global 55,15. "A busca importa muito menos que a leitura".
- MuSiQue (Tab. 21, 22): produto de caminho 75,97 → todos os estados 80,14 (+4,17 [3,02; 5,31]); tirar a raiz custa 3,88.
- Profundidade ganha de largura; ramificar não ajuda no MuSiQue (árvore − cadeia = −0,58 [−1,59; 0,48]).
- Visão de recuperação **na inferência**: +1,31 no MuSiQue sobre a leitura global, +3,94 sobre o ranking de caminhos (Tab. 19).
- **Não há ablação das amostras de recuperação no treino.**

### 6. Limitações e futuro, segundo os autores (seção 8, "Limitations")
- Custo extra de codificação; desempenho varia entre bases; temperatura e profundidade não reajustadas para outros codificadores.
- Abertos: índice da Wikipédia inteira, busca aproximada, comparação com decomposição por LLM; uma só rodada de treino (várias sementes ficam para depois).
- Diferenças para o GRITHopper incluem espinha dorsal, dados e objetivo.

### 7. Crítica nossa
- Nada mede quanto vale treinar com observação errada. Não serve de evidência para o nosso plano.
- No MuSiQue, com a mesma árvore e leitura, RDR e GRITHopper **empatam** (+0,08 [−1,12; 1,31], apêndice B.3). A vantagem na Tab. 1 vem em boa parte da leitura.
- A comparação cadeia/último estado (32,19) é um espantalho em parte: o operador não foi treinado para ranquear tudo no último passo.
- Não comparável ao nosso: 8B, 4,75 milhões de amostras, corpus aberto, recall@5, não conjunto exato entre 20.

### 8. Propostas para aumentar o ganho no nosso cenário

**A1. Leitura global sobre os estados, sem treinar.** Somar o softmax das notas de todos os estados (cadeia gulosa; depois árvore b=3) em vez de ficar com a ordem gulosa; escolher os k melhores.
- Por que: +4,17 no MuSiQue só de pontuar com todos os estados (Tab. 22); pode desfazer um pick errado, o que nosso iterativo não faz.
- Palpite: 0 a +4 pontos de conjunto exato; maior em recall@5. Pode perder nas cadeias de 3 e 4 saltos, porque passagens do 1º salto dominam a média (o ganho deles usa um operador treinado para isso).
- Custo: cadeia, zero passes extras (74 por pergunta); árvore, cerca de 260 passes; < 1 h de T4 na avaliação.
- Já feito: CombSUM clássico; o RDR. Em seletor cross-encoder de pool fechado, não procurei.
- Experimento que mata: aplicar a leitura às notas por passo de um seletor já treinado (do disco, se salvas; senão CPU). Se não ganhar ≥1 ponto nas perguntas de desenvolvimento, parar.

**A2. Duas visões fundidas (seguir a cadeia + "a última está errada").** Pontuar cada estado também sem o último pick, fundir por z-score.
- Por que: +1,31 no MuSiQue. Palpite: 0 a +1. Custo: cerca do dobro da inferência. Já feito: o RDR; nosso exp34 testou retirar um pick e não passou a marca. **Prioridade baixa**; morre junto com A1.

---

## Ficha B: Qiu et al. (treino nos próprios estados)

### 1. Identificação
- *Retrieving from Your Own Mistakes: On-Policy Training of Embedding Models for Multi-Hop Retrieval-Augmented Generation*. Chenjie Qiu, Zixuan Zeng, Shaobin Shi, Bingfeng Chen, Dongsheng Luo, Boyan Xu. 2026.
- Preprint arXiv 2610.40409, v1 de 29/10/2026. https://arxiv.org/abs/2610.40409

### 2. O que foi lido e como
- HTML v1 inteiro com apêndices A a F, pelo navegador. Figuras não vistas (só o que o texto diz delas).
- Código (github.com/yausankit/on-policy-state-training): `core.py`, `states.py`, `train.py`, `rollin_fixed.py`.

### 3. Método
- **Modelo:** Qwen3-Embedding-0.6B, LoRA posto 16 só na consulta (4,6M treináveis); documentos fixos.
- **Dados:** 1.800 perguntas de treino do MuSiQue + 200 de validação; cerca de 4.700 estados por regime.
- **Controle (teacher forcing):** histórico = subconjunto **aleatório** de apoios, em ordem da cadeia.
- **Método:** a cada época o codificador atual faz 4 passos gulosos em cada pergunta; metade dos estados de treino são ouro, metade visitados (sorteados sem repetição). A 1ª época usa o rastro de um modelo teacher forcing.
- **Rótulo:** o primeiro apoio que falta; os outros que faltam saem do denominador.
- **Negativos:** 15 do top-100 do codificador congelado para aquele estado (sem apoios) + os 256 candidatos do lote; τ=0,05; AdamW 3e-4; até 10 épocas, parada por C@5 de cadeia.
- **Inferência:** cadeia gulosa, 4 passos no MuSiQue (8 nas cadeias longas); os escritos primeiro, o resto pela nota máxima.
- **Custo:** RTX 4090; teacher forcing 37 min, on-policy 60 min (32 de rastros); 0,10 s/pergunta.

### 4. Contribuição e resultados
Métrica: C@5 = fração de perguntas com **todos** os apoios no top-5 (k não informado; corpus 11.656; 1.000 perguntas).

| MuSiQue | R@5 | C@5 |
|---|---|---|
| Search-R1 7B | 66,7 | 36,5 |
| On-policy, 5 sementes (Tab. 1) | 73,5±0,4 | 49,3±0,4 |
| On-policy, semente 13 (Tab. 3) | 74,2 | 50,5 |
| Teacher forcing, semente 13 | 69,9 | **44,6** |
| Sem atualizar os rastros | 71,8 | 48,4 |
| Sem cadeia | 54,6 | 18,9 |

O que importa nos estados (Tab. 4, C@5): ouro 44,6; contaminação sintética fixa 47,9; sintética reamostrada 47,1; visitados uma vez 48,4; uma coleta reamostrada 47,0; **renovados a cada época 50,5**.

Proporção (apêndice C): 50% é o melhor; só visitados fica 1,2 abaixo e já dá cerca de 80% do ganho.

Cadeias longas, C@10 (Tab. 3): HotpotQA-Long 22,3 → 28,0; 2Wiki-Long 24,3 → 34,7.

### 5. Análise dos autores
- O ganho vem de **recuperar após erro**. Nos mesmos 3.403 estados: histórico limpo 67,0 contra 69,0; um erro 25,0 → 35,8; dois ou mais 14,5 → 29,2.
- Apagar as passagens erradas leva o teacher forcing de 20,8 para 32,1 (o erro custa 11,3); o on-policy perde só 2,2.
- Contaminação explica cerca de metade; o resto é acompanhar o codificador atual.
- Negativos: com o mesmo pool por pergunta, o ganho cai de 5,9 para 3,8 (apêndice B): a maior parte vem dos históricos.
- Feixe ajuda o teacher forcing em 2 a 3 pontos e não fecha a diferença (4 pontos com feixe 4: 46,3 contra 50,7).
- Com 4 saltos, C@5 fica abaixo de 10% para os dois.

### 6. Limitações e futuro, segundo os autores
- **Não há seção de limitações nem de trabalhos futuros.** A conclusão (seção 6) só restringe as implicações "ao cenário estudado" e sugere que outros relatem quanto os estados de teste saem da distribuição de treino.

### 7. Crítica nossa
- A ablação principal (44,6 contra 50,5) é **uma semente, sem intervalo**; as 5 sementes só existem para o método, não para o controle. Os 0,4 de desvio e os 1,2 entre as duas versões do método sugerem que o efeito de ~5 é real, mas não está estabelecido.
- C@5 com 4 picks perdoa erro em 2 e 3 saltos. Não há conjunto exato com k conhecido; ali, o ganho esperado é o dos estados limpos (1 a 2 pontos por passo).
- Não compara histórico aleatório com prefixo ordenado no teacher forcing, nem a regra "recuperar" com "rejeitar prefixo errado" (Beam Retriever).
- O código chama o conjunto de teste de `design`; pode indicar uso durante o desenvolvimento, não dá para saber. A seleção de checkpoint usa as 200 de validação.
- É o artigo mais próximo da nossa escala (modelo pequeno, ~2 mil perguntas), mas o codificador é bi-encoder com LoRA e corpus aberto. Já está registrado em `research/S2LMR_MAP.md`.

### 8. Propostas para aumentar o ganho no nosso cenário

**B1. On-policy renovado no iterativo.** Metade dos estados de prefixo ouro, metade dos rastros do próprio seletor, renovados por época; positivos = apoios que faltam; negativos = todos os não apoios do pool. Métrica primária: todos os apoios em k+1 picks (ou recall@5); conjunto exato como secundária.
- Por que: +5,9 C@5 (Tab. 3) e recuperação quase dobrada após erro.
- Palpite: +2 a +5 em "todos em k+1"; **0 a +1,5 em conjunto exato com k dado**. Não é o "ganho forte" que procuramos se a métrica for conjunto exato.
- Custo: nosso treino iterativo leva 4,9 min na T4; com rastros, uns 10 a 15 min (palpite). Três braços × 3 sementes com avaliação: 2 a 4 h.
- Já feito: Qiu; DAgger. Em cross-encoder de pool fechado, não procurei.
- Experimento que mata (sem treinar): o contrafactual deles no nosso seletor. Nos estados contaminados, comparar o próximo acerto com e sem a passagem errada. Se apagar render menos de 5 pontos (eles: 11,3), não treinar. O exp34 é parente, mas não respondeu isto.

**B2. Contaminação sintética com iscas.** Inserir no prefixo ouro passagens erradas, sobretudo iscas, mantendo o alvo; sem rastros.
- Por que: contaminação sintética deu 47,9 contra 44,6, metade do ganho (Tab. 4).
- Palpite: +1 a +3 em k+1; ~0 em conjunto exato. Atua depois do erro, não impede escolher a isca (o exp39, iscas como negativos, já não ajudou).
- Custo: um treino, sem mudar o código de avaliação; 1 a 2 h com sementes.
- Já feito: Qiu; RDR (sem ablação); literatura de distratores em RAG.
- Experimento que mata: o mesmo contrafactual de B1.

**B3. On-policy + decisão em nível de conjunto.** Treinar como B1 com 4 picks e depois escolher k entre os picks (por leitura global, A1, ou reordenação), para que a recuperação vire conjunto exato.
- Por que: é o único caminho pelo qual um pick recuperado conta no conjunto exato com k dado; o exp33 mostra espaço (4,6 no 1º pick; até 14,9 depois, teto).
- Palpite: 0 a +3. Custo: B1 + avaliação em CPU. Já feito: não procurei.
- Experimento que mata: com o seletor atual, medir o melhor conjunto possível de tamanho k entre k+1 picks e quanto a reordenação simples recupera; se recuperar < 2 pontos, parar.

**Ordem barata:** A1 (sem treino) → contrafactual de B1 → B1/B2 só se o contrafactual passar.
