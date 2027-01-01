# Atalhos, hipóteses rivais e a ideia da ponte

Estado em 2027-01-01. **Tudo aqui é exploratório**: nada foi registrado e nada rodou em GPU. As contas novas são de CPU,
sobre perguntas de desenvolvimento que o projeto já leu várias vezes.

## 0. Em um minuto

- O "paper do Clark" é Clark, Yatskar e Zettlemoyer (2019); o "Draft" é quase certamente o **DRiFt** de He, Zha e Wang
  (2019). Os dois treinam um modelo **só com o viés** e depois um modelo principal que só precisa explicar o que o viés
  não explica. É a mesma conta, escrita de dois jeitos.
- **Achado novo (exploratório, 701 perguntas):** quando existe no contexto uma passagem que **não** é evidência mas contém
  o texto da resposta-ponte (um "isca"), o seletor iterativo **não ganha nada** sobre o de uma passada: −3,1 pontos
  [−10,1; 3,7]. Sem isca ganha +16,6 [10,3; 23,0]. A diferença entre os dois ganhos é −19,7 [−29,5; −10,7] e se repete só
  com 2 saltos (−17,9 [−29,4; −6,4]). Nas perguntas com isca, 62% das escolhas erradas do iterativo são iscas (o acaso
  daria 19%; uma passada, 46%).
- Isso concorda com o que o repositório já tinha (exp19 e exp21: treinar com evidência reforçou o casamento de nomes e
  não o papel na relação). **A leitura mais simples hoje é: o ganho da iteração é, em boa parte, seguir nomes.**
- Não é só ruim: vira a pergunta da tese (seção 7) e dá um teste que a banca aceita, porque tem um resultado que nos
  derrubaria.
- A "ponte" do ResNet serve como desenho (seção 3), mas garante só que o modelo base está contido no novo. Não garante
  que o termo novo raciocina.

## 1. Clark e DRiFt

### 1.1 Quanto foi lido

Toda a leitura foi por uma ferramenta que devolve um resumo do texto da página, não o PDF cru. As equações abaixo foram
reescritas a partir desses resumos e **precisam ser conferidas no PDF antes de irem para a dissertação**.

| Trabalho | O que foi lido |
|---|---|
| Clark et al. 2019 (arXiv 1909.03683) | texto inteiro, da introdução aos apêndices A a E; a figura 2 não |
| He et al. 2019, DRiFt (arXiv 1908.10763) | seções 1 a 4.4 por uma fonte, 4.4 até o apêndice por outra; os resultados de "Swap" não apareceram no texto |
| Min et al. 2019 (ACL P19-1416) | texto inteiro |
| Chen e Durrett 2019 (arXiv 1904.12106) | texto inteiro (versão 1) |
| Trivedi et al. 2020, DiRe (arXiv 2005.00789) | seções 1 a 6 e apêndices; a tabela de resultados não veio legível, só os números do texto |
| Trivedi et al. 2022, MuSiQue (arXiv 2108.00573) | construção e experimentos inteiros; figuras não |
| Utama et al. 2020; Mendelson e Belinkov 2021; Ravichander et al. 2023; Tang et al. 2021; Ho et al. 2022 (revisão); Yang et al. 2025; Yao et al. 2025; CofCA 2024; Sidiropoulos et al. 2021; Lu et al. 2025; Yoon et al. 2026; Mukhopadhyay et al. 2026 | um resumo de cada um, pedido com foco em método, números e limites |
| ResNet, ReZero, LoRA, RUBi, Sanh et al. 2021, Karimi Mahabadi et al. 2020, Gardner et al. 2020 e 2021, Jiang e Bansal 2019 | **de memória, não relidos agora**; conferir antes de citar |

### 1.2 Clark, Yatskar e Zettlemoyer (2019)

**Ideia.** Se sabemos qual é o atalho, treinamos primeiro um modelo que só enxerga o atalho. Depois treinamos o modelo
principal **somado** a ele e, no teste, usamos só o principal. Como o atalho já foi "pago" pelo modelo de viés, o
principal não ganha nada em aprendê-lo.

Notação: p_i é a distribuição do modelo principal no exemplo i; b_i, a do modelo só-viés, já treinado e congelado.

```
Reponderar (linha de base):   peso do exemplo i = 1 − b_i[rótulo certo]
Produto de vieses:            p̂_i = softmax( log p_i + log b_i )
Mistura aprendida:            p̂_i = softmax( log p_i + g(x_i) · log b_i ),   g(x) = softplus( w · h_i )
Mistura aprendida + H:        perda += w_H · H( softmax( g(x_i) · log b_i ) )
Teste:                        só p_i
```

- O produto sai da regra de Bayes, supondo que viés e "resto" são independentes dado o rótulo.
- A mistura deixa o modelo decidir, exemplo a exemplo, quanto confiar no viés. Sem o termo de entropia, g vai para perto
  de zero e o método vira treino comum (no SQuAD adversarial, g médio 0,13 sem a penalidade e 5,16 com ela).

**O que testaram** (viés usado entre parênteses): MNLI sintético (primeira palavra da hipótese), VQA-CP v2 (tipo da
pergunta), MNLI→HANS (sobreposição de palavras), SQuAD adversarial (TF-IDF da frase), TriviaQA-CP (tipo de entidade).

| Conjunto | Sem nada | Produto | Mistura + H | Custo no domínio |
|---|---|---|---|---|
| VQA-CP v2 | 39,2 | 39,9 | 52,1 | não relatado |
| HANS, BERT | 62,4 | 67,9 | 66,2 (reponderar: 69,2) | MNLI 84,2 → 83,0 a 84,0 |
| SQuAD AddSent, F1 | 42,5 | 47,2 | 51,8 | dev 80,6 → 75,9 |
| TriviaQA-CP local, EM | 41,2 | 44,4 | 47,8 | dev 59,3 → 57,7 |

**Limites que os próprios autores escrevem:**

1. O peso da entropia foi **ajustado no conjunto de teste**. Os números de "+H" são otimistas.
2. É preciso conhecer o viés de antemão.
3. Ganhar fora do domínio custa dentro do domínio.
4. O método reduz, na prática, os exemplos de treino que o viés já resolve.
5. No caso sintético "dependente", o produto simples aprende a **cancelar** o viés (erra de propósito), pior que um
   modelo neutro.
6. Variância alta entre execuções no HANS com BERT.

### 1.3 DRiFt (He, Zha e Wang, 2019)

**Ideia.** A mesma, contada como ajuste de resíduo. Separa-se a entrada em traços de viés b(x) e semântica g(x), supondo
independência dado o rótulo e que só p(y | b(x)) muda entre treino e teste.

```
1. Treinar o modelo de viés f_s sobre uma entrada insuficiente I(x) (por exemplo, só a hipótese). Congelar.
2. Treinar f_d minimizando a perda de  f_s(I(x)) + f_d(x)   só nos parâmetros de f_d.
3. Teste: só f_d.

Com entropia cruzada:  p_a ∝ exp(f_s + f_d) = p_s · p_d     (o mesmo produto do Clark)
Objetivo = verossimilhança comum de p_d  −  R(x),   R(x) = −log Σ_k p_s(k | I(x)) · p_d(k | x)
```

- Se o viés já acerta com certeza, o gradiente daquele exemplo é zero. Se o viés é uniforme, vira treino comum.
- Modelos de viés: só a hipótese (BERT), saco de palavras (CBOW) e traços feitos à mão (palavras em comum, palavras só
  da hipótese, Jaccard, negação, diferença de comprimento).
- HANS, BERT, F1 da classe "não acarreta" em sobreposição lexical: 7,8 no treino comum e 79,8 com DRiFt-Hypo.
- Remover os exemplos que o viés acerta ("Rm") ajuda no desafio e destrói o domínio (SNLI 90,8 → 35,8 com CBOW).

**Limites que eles escrevem:**

1. Depende de conhecimento prévio do viés ("as melhoras dependem em grande parte de conhecimento específico da tarefa").
2. Se o viés explica tudo no treino (p_cheat = 1), o gradiente some e o método não ajuda.
3. Um modelo de viés forte demais leva junto informação útil: DRiFt-CBOW derruba o modelo DA de 85,3 para 62,6 no SNLI.
4. Perde no domínio, porque não otimiza mais a distribuição de treino e sobra menos exemplo efetivo.
5. O resumo lido diz que o artigo **não** menciona "gradient boosting" nem "produto de especialistas" pelo nome.

### 1.4 O que os dois têm em comum e o que é atual

| Ponto | 2019 | Hoje |
|---|---|---|
| Viés | conhecido e escrito à mão | aprendido por um modelo fraco ou pouco treinado (Utama et al. 2020: cópia do modelo treinada em 2 mil exemplos; Sanh et al. 2021, de memória) |
| Garantia | "melhora no conjunto de desafio" | Ravichander et al. 2023: tirar o viés conhecido **aumenta** o apoio em um viés escondido; Mendelson e Belinkov 2021: o viés fica **mais** fácil de extrair das representações depois do debiasing |
| Avaliação | um conjunto adversarial | intervenção causal: apagar ou trocar um pedaço da entrada e medir o efeito (Mukhopadhyay et al. 2026; Yoon et al. 2026) |
| Multi-salto | Min et al. e Chen e Durrett mostram que um modelo de uma passagem resolve boa parte do HotpotQA | MuSiQue construído contra isso; em LLMs, Yang et al. 2025 mostram que sem controlar coocorrência o "raciocínio latente" sai três vezes maior |

**Consequência para nós:** PoE e DRiFt são ferramentas válidas, mas nenhuma prova que o modelo raciocina. O que convence
hoje é o par: (a) um modelo só-viés **declarado antes** e (b) um teste de intervenção com resultado que pode nos derrubar.

### 1.5 Atalhos em multi-salto

- **Min et al. 2019.** BERT de uma passagem faz 67,08 de F1 no HotpotQA com distratores. Em 100 perguntas de ponte, só
  27% pedem dois saltos; 35% caem por distratores fracos (casar tipo de entidade). Distratores adversariais derrubam para
  46,84, mas **retreinar recupera para 60,10**: distrator difícil sozinho não garante raciocínio.
- **Chen e Durrett 2019.** Um modelo que pontua cada frase isolada acha a frase da resposta em 57,2% do HotpotQA; sem
  contexto algum, 59,7% no WikiHop. Recomendam testar todo conjunto novo com um modelo fatorado por frase.
- **DiRe (Trivedi et al. 2020).** "Raciocínio desconectado": o modelo acerta juntando saídas obtidas em contextos
  que nunca contêm todas as evidências. Para seleção, a sonda é: tirar a evidência 2 e pedir a 1, tirar a 1 e pedir a 2;
  se a união dá o conjunto certo, não houve ligação. No HotpotQA a identificação de parágrafos chega a 91,2 de F1 assim.
  A correção é um teste de **suficiência**: o modelo tem de dizer quando falta evidência.
- **MuSiQue (Trivedi et al. 2022).** Filtra subperguntas respondíveis sem o passo anterior, separa treino e teste por
  subpergunta e busca distratores com a pergunta **sem as menções da resposta intermediária**. Resultado: modelo de uma
  passagem 32,0 de F1 (64,8 no HotpotQA), só-contexto 0,0 de F1 de evidência (67,6 e 92,0 nos outros), DiRe 37,8 na
  resposta e **63,4 no F1 de evidência** (o melhor modelo tem 79,2). Sem o filtro de desconexão o modelo de uma passagem
  sobe para 59,2; sem a separação treino/teste, 85,1.
- **O que o MuSiQue não controla** (inferido do texto; o artigo não tem seção de limites): o filtro foi aplicado em pares
  de 2 saltos e, nas cadeias longas, só à primeira pergunta; os limiares foram escolhidos à mão; os filtros usam
  transformers, então o conjunto pode ser difícil justamente para transformers; e **nada impede que a passagem seguinte
  repita o nome da ponte**, que é exatamente o atalho que medimos abaixo.
- **Tang et al. 2021.** Entre as perguntas multi-salto acertadas, 49,8% a 60,4% têm ao menos uma subpergunta errada.
- **Recentes, em recuperação.** Yoon et al. (arXiv 2612.06892): re-ranqueadores perdem a passagem-ponte porque ela não
  se parece com a pergunta; acrescentar a entidade-ponte à consulta sobe o acerto do último salto no MuSiQue de 54,2% para
  74,6%, e uma entidade de controle com mesmo tamanho, tipo e frequência dá 51,3%. É o desenho de controle que devemos
  copiar. Lu et al. (arXiv 2502.04645): um cross-encoder MiniLM implementa uma variante semântica do BM25 (correlação
  0,82 com um modelo linear de casamento de termos). Nossos seletores são da mesma família, então a hipótese "casa
  palavras" é a hipótese nula natural, não uma suspeita exótica.

## 2. Bateria de controle de atalhos para a nossa tarefa

Unidade de análise: grupo de perguntas ligadas. Métrica: conjunto exato, k dado. "Pontos" são pontos percentuais.

### 2.1 Modelos só-viés (declarar antes de treinar qualquer coisa)

| Nome | Entrada | Traços | Hoje (exploratório) |
|---|---|---|---|
| B0 posição e tamanho | índice da passagem, log do número de tokens | — | **0,4 e 0,3** de conjunto exato; posição média da evidência 0,509 (uniforme = 0,5); tamanho médio 88,8 contra 83,7 tokens |
| B1 lexical pergunta-passagem | BM25, cobertura de IDF da pergunta, título na pergunta, nomes capitalizados em comum | frequência de palavra entra pelo IDF | **8,0** (7,4 sem título) |
| B2 ligações lexicais, sem rede | B1 + título citado em outra passagem, nomes em comum, cosseno tf-idf entre passagens, modelo passo a passo | — | 31,5 a 32,1 (577 perguntas, README da tese) |
| B3 uma passada + ligações lexicais | nota do cross-encoder de uma passada + ligações de B2 | — | **58,0** (iterativo neural: 54,2) |
| B4 só nomes no prefixo | iterativo recebendo só os nomes-ponte | — | exp21: igual ao posto 2 com passagens inteiras |

Leitura: posição e tamanho estão descartados como atalho. O atalho que importa é **passagem-a-passagem por nomes**
(B2, B3, B4), não pergunta-a-passagem (B1).

### 2.2 Recortes fixos, relatados em toda tabela

| Recorte | Definição | n em 701 |
|---|---|---|
| com isca | para cada ligação da cadeia existe passagem não-evidência que contém o texto da resposta-ponte | 195 |
| sem isca | o contrário | 506 |
| ligação visível por título | em toda ligação, o título de uma evidência aparece no texto da outra | 137 |
| B1 acerta o conjunto | o só-viés unário acerta | 56 |

Números de hoje (uma passada / iterativo / B3):

| Recorte | Uma passada | Iterativo | B3 | Iterativo − uma passada |
|---|---|---|---|---|
| com isca | 31,3 | 28,2 | 39,0 | −3,1 [−10,1; 3,7] |
| sem isca | 47,6 | 64,2 | 65,3 | +16,6 [10,3; 23,0] |
| 2 saltos, com isca (124) | 33,9 | 32,3 | 42,7 | |
| 2 saltos, sem isca (240) | 64,2 | 80,4 | 83,8 | |
| 3 saltos, com isca (68) | 27,9 | 22,1 | 33,8 | |
| 3 saltos, sem isca (152) | 44,1 | 57,2 | 62,5 | |
| 4 saltos, sem isca (114) | 17,5 | 39,5 | 30,4 | |
| título visível | 51,1 | 67,9 | 76,9 | +16,8 [8,6; 25,0] |
| título não visível | 41,1 | 50,9 | 53,4 | +9,8 [3,7; 16,1] |

Cuidados: a definição foi escrita hoje, depois de ver os outros resultados; "isca" usa casamento de texto, e respostas
curtas (um ano, uma sigla) geram iscas falsas; com 4 saltos quase não há perguntas com isca em todas as ligações (3), então
o recorte não serve ali; perguntas com isca são mais difíceis também para uma passada, mas 31% não é piso.

Dois fatos que apontam em direções diferentes e devem ir juntos no texto:

- Das 146 perguntas que o iterativo ganha sobre uma passada, 80 (55%) também são ganhas por B3. Entre as 399 que uma
  passada erra, os dois acertam juntos 20,1%; se fossem independentes, 11,6%.
- Com 4 saltos o iterativo faz 38,5 e B3 29,6. **É onde pode haver algo além de ligações de palavras**, e é o recorte
  com menos poder (117 perguntas).

### 2.3 Treino contra o viés

O viés é B2 (ligações lexicais, sem rede), congelado. s é a nota do nosso modelo para um conjunto ou para um passo.

```
PoE / DRiFt:        treino com  log P̂(S) ∝ s_θ(S) + b_B2(S);   teste com s_θ
Mistura aprendida:  log P̂(S) ∝ s_θ(S) + g(q) · b_B2(S),  g = softplus(w · h_q);  relatar g médio por recorte
Reponderar:         peso da pergunta = 1 − P_B2(conjunto certo)
```

Como a normalização é exata sobre os conjuntos de tamanho k (no máximo 4.845), o produto é exato: soma-se log-potencial.

- **Marca para passar:** no recorte com isca, ganho de pelo menos 4 pontos sobre o mesmo modelo sem debiasing, com
  intervalo acima de zero, **e** perda de no máximo 3 pontos no recorte sem isca.
- **Falsifica:** ganho abaixo de 4 com isca, ou o modelo passa a escolher menos iscas mas erra igual (trocou um atalho por
  outro, como em Ravichander et al.). Para ver isso, relatar a fração de erros que são iscas.
- **Não usar a penalidade de entropia** sem um conjunto de ajuste separado: foi o ponto fraco do Clark.
- **Custo:** o mesmo treino do braço, mais B2 em CPU. Estimativa: uma execução extra por braço e semente.

### 2.4 Testes de intervenção (sem treinar nada; só pontuar)

Todos usam a decomposição anotada do MuSiQue (subperguntas, resposta e parágrafo de cada salto). Custo estimado de cada
um: da ordem de 20 a 40 minutos de T4 por modelo, pela duração do exp26 (40 minutos, 1.156 perguntas, sem treino). Não medido.

| Teste | Intervenção | Se raciocina | Se casa palavras | Marca |
|---|---|---|---|---|
| T1 isca natural | nenhuma; recorte com isca | ganho sobre uma passada parecido nos dois recortes | ganho some com isca | diferença dos ganhos com limite inferior acima de −5 |
| T2 isca injetada | escrever o nome-ponte em uma passagem não-evidência do mesmo tipo; controle: um nome de mesmo tamanho e frequência que não é a ponte | cai pouco e igual nos dois | cai com a ponte e não com o controle | queda(ponte) − queda(controle) abaixo de 3 pontos |
| T3 renomear com coerência | trocar o nome-ponte por um nome novo em **todas** as passagens | não muda | não muda (o casamento continua) | serve para medir o ruído da troca; queda acima de 2 pontos invalida T2 e T4 |
| T4 quebrar a cadeia | trocar o nome-ponte só na evidência do salto seguinte | cai pouco: a relação da subpergunta ainda aponta a passagem | cai até o nível de uma passada | reter pelo menos 50% do ganho sobre uma passada |
| T5 só nomes no prefixo | prefixo reduzido aos nomes-ponte (já existe no exp19 e exp21) | pior que o prefixo inteiro | igual | prefixo inteiro − só nomes com limite inferior acima de 0 e pelo menos 3 pontos |
| T6 papel trocado | trocar sujeito e objeto da relação no prefixo (exp19) | a nota muda na direção certa | não muda | acerto de papel acima do controle que nunca viu evidência |
| T7 DiRe para seleção | tirar cada evidência do contexto e ver se a união das escolhas ainda dá o conjunto | união raramente certa | união quase sempre certa | nota DiRe no máximo igual à do modelo de uma passada |
| T8 suficiência | tirar uma evidência; o modelo de conjunto deve baixar P(melhor conjunto) | probabilidade máxima cai | não cai | AUC de "contexto completo contra incompleto" acima de 0,70 |
| T9 coerência com as subperguntas | pontuar cada subpergunta (com a resposta anterior no lugar de #1) | acerta o conjunto e as subperguntas | acerta o conjunto errando subperguntas | fração "conjunto certo, alguma subpergunta errada" menor que a de uma passada |

Observações:

- T3 é o controle dos outros. Sem ele, qualquer queda pode ser só texto estranho.
- T4 é o teste mais forte e o mais arriscado: hoje a aposta honesta é que **falha** (exp19: trocar papéis move a nota em
  0,14 a 0,25 logit; nomear uma pessoa move 3,8 a 6,4).
- T5 e T6 já têm dados. exp19: o modelo treinado com evidência vai a 77,8 com as passagens certas e 72,9 só com os nomes;
  o controle sem evidência útil vai a 69,6 só com nomes. exp21: para o posto 16, passagens inteiras contra só nomes dá
  +1,9 [−1,5; 5,2].
- T7 tem um problema de definição: com k dado, um modelo de uma passada **é** desconectado por construção. A sonda só
  informa quando comparada entre braços.

### 2.5 O que cada resultado permite dizer

| Resultado | Frase que podemos escrever |
|---|---|
| T1, T2 e T4 falham, T5 empata | "o ganho da seleção condicionada é propagação de nomes" (tese diagnóstica, forte e defensável) |
| debiasing passa em T1 e T2 | "um treino contra ligações lexicais produz ganho que resiste a iscas" |
| passa também em T4 e T6 | só então: "usa a relação" |
| tudo empata dentro do ruído | "não demonstrado", com o efeito mínimo detectável ao lado |

## 3. A ponte como desenho

### 3.1 De onde vem

No ResNet (de memória), redes mais fundas tinham **erro de treino** maior, então o problema era otimizar, não
generalizar. A saída y = x + F(x) deixa a rede rasa contida na funda: basta F = 0. Versões posteriores (ReZero, LoRA com
uma matriz iniciada em zero) fazem o bloco novo começar exatamente em zero.

### 3.2 Forma para a nossa tarefa

Base: nota de uma passada u_j = s_Q(q, c_j). Estrutura: ligação g_θ(i, j) entre passagens.

```
Passo a passo:     nota(j | S) = u_j + γ · agg_{i ∈ S} g_θ(i, j)          γ iniciado em 0
Conjunto inteiro:  log P(S) ∝ Σ_{j ∈ S} u_j + γ · Φ_θ(S)
                   Φ_θ(S) = log det L_θ(S) − Σ_{j ∈ S} log r_j           (só a parte de ligação da árvore)
Porta por pergunta: γ(q) = softplus(w · h_q + c),  c bem negativo no início
```

Com γ = 0 a escolha gulosa é o top-k do unário, e o conjunto mais provável do modelo de conjunto também (troca-se um
elemento por outro de nota maior e a probabilidade sobe). **Teste de unidade obrigatório:** forçar γ = 0 no teste e
reproduzir as escolhas do modelo base em todas as perguntas.

### 3.3 O que garante e o que não garante

| Garante | Não garante |
|---|---|
| no passo zero, o modelo é o base, bit a bit | que continue pelo menos tão bom depois de treinar (precisa escolher entre γ = 0 e γ treinado em validação separada) |
| o braço "sem estrutura" é um caso do mesmo código: diferença de parâmetros e de treino fica isolada em γ e θ | que θ aprenda relação; a ponte deixa passar **qualquer** sinal útil, inclusive nomes |
| γ é um número legível: quanto de estrutura o modelo quis | que γ pequeno signifique "estrutura inútil" (escala de g compensa; normalizar g ou relatar γ · desvio de g) |
| com a base congelada, a estrutura só recebe gradiente onde a base erra | que isso seja bom: sobram menos exemplos efetivos, o mesmo limite do DRiFt |

### 3.4 Iniciar, congelar, ordem

- **Início:** γ = 0 e θ **aleatório**. Se os dois começam em zero, o gradiente de θ é γ · ∂g = 0 e o de γ é g = 0: nada
  se move.
- **Fase 1:** treinar a base (uma passada). Congelar.
- **Fase 2:** treinar θ e γ com a base congelada (ajuste de resíduo).
- **Fase 3 (braço separado):** soltar a base com taxa menor.
- **Controle obrigatório:** o mesmo modelo treinado junto desde o início, com o **mesmo número de atualizações e a mesma
  busca de taxa**. Sem ele, "a ponte ajuda" se confunde com "treinou mais".
- **Relatar:** curva de γ, γ por número de saltos, e o resultado com γ zerado no teste.

### 3.5 Relação com ajuste de resíduo: dois usos que não se misturam

| Uso | Soma no treino | No teste | Para quê |
|---|---|---|---|
| Ponte (ResNet) | base + γ · estrutura | **os dois** | não perder o que a base já faz |
| Debiasing (Clark, DRiFt) | viés + modelo | **só o modelo** | impedir que o modelo aprenda o viés |

Dá para combinar: treino com b_B2 + u + γ · Φ, teste com u + γ · Φ. A estrutura então só é paga pelo que nem a base nem
as ligações lexicais explicam. É a versão mais defensável da proposta e, se γ for a zero, o resultado é informativo.

### 3.6 Por que o exp27 falhou (lido em README, PROTOCOL e tabela de resultados)

O exp27 **já era uma ponte**: nota = s_Q congelado + delta, com delta iniciado como cópia de s_Q e camada de saída zerada.

| Braço | Conjunto exato | Prefixo certo | Prefixo errado |
|---|---|---|---|
| base congelada | 38,6 | 73,5 | 73,5 |
| resíduo com penalidade (a proposta) | 42,1 | 76,5 | 73,5 |
| resíduo sem penalidade (ponte pura) | 54,1 | 83,7 | 70,5 |
| concatenação comum | 58,1 | 82,9 | 46,5 |

O que os números sustentam:

1. **A ponte pura funcionou razoavelmente**: +15,5 sobre a base, 4,1 abaixo da concatenação ([−7,5; −0,8]) e igual a ela
   com prefixo certo (+0,8 [−1,5; 3,1]). Isso foi visto depois, não estava registrado.
2. **O que matou foi a penalidade** delta² sob prefixo errado: tirou 12,0 pontos [−14,7; −9,4].
3. **O alvo estava errado**, como o README diz: com escolha gulosa, um erro anterior já perde o conjunto exato, então
   robustez a prefixo errado não pode subir essa métrica.

O que os números **não** dizem é por que a penalidade também encolheu o delta com prefixo certo. Hipóteses, nenhuma
testada: (a) o modelo não distingue bem prefixo certo de errado, então zerar num caso zera no outro; (b) um único peso de
penalidade, sem varredura; (c) metade dos prefixos errados vinha de outra pergunta, fáceis demais, e a outra metade da
mesma pergunta, difíceis demais. Controle: varrer o peso (0; 0,01; 0,1; 1) e medir com uma sonda se o modelo separa os
dois tipos de prefixo.

Ligação com a seção 2: "prefixo errado" no exp27 eram passagens não-evidência quaisquer. O caso que importa é o prefixo
ou candidato **que compartilha o nome-ponte**. Uma penalidade só nas iscas é outra proposta, mais estreita, e não foi
testada.

## 4. Explicações rivais para cada afirmação planejada

Afirmações: **A1** modelar relações entre candidatos ajuda; **A2** conjunto inteiro contra passo a passo; **A3** árvore
contra ligação livre; **A4** não perde para o iterativo; **A5** o ganho não é só atalho.

| Explicação rival | Atinge | Controle que a exclui | Situação |
|---|---|---|---|
| Mais parâmetros | A1, A3 | ponte com γ = 0 (mesmo código); braço com os mesmos parâmetros e ligações embaralhadas entre passagens | **sem controle**; acrescentar o braço embaralhado |
| Atalho de título ou lexical | A1, A4, A5 | B2 e B3 como linhas de base; recortes com e sem isca; T2 a T5; títulos escondidos | parcial: sem título, metade A→B dá 50,9 e 56,9, ainda perto do iterativo; falta T2 a T4 |
| Ajuste desigual | A1 a A4 | mesma grade de taxa e mesmo número de execuções por braço; escolha em perguntas separadas (desenho do exp35, registrado e não rodado) | **sem controle** no exp36 em rascunho |
| Conjunto/passo confundido com árvore/livre | A2, A3 | desenho 2 × 2 com os mesmos potenciais: {conjunto, passo} × {árvore, livre} | parcial: "passo a passo com os potenciais da árvore" existe; falta "passo a passo livre" com o mesmo código |
| Amostra de treino | todas | reamostrar as perguntas de treino (não só a semente); hoje são sempre as mesmas 1.000 | **sem controle**; 3 amostras × 3 sementes |
| k dado | A1 a A4 | relatar também com k previsto e com F1 de conjunto | **sem controle**; secundário, mas a banca pergunta |
| Comparador iterativo fraco | A4 | iterativo com a mesma busca de taxa, mesma quantidade de dados e busca em feixe; relatar por saltos (com 4 saltos o iterativo ganha: 38,5 contra 29,6) | **sem controle**; é o ponto mais frágil de A4 |
| Combinador ajustado em perguntas de desenvolvimento que o comparador nunca viu | A4 (os 58,0 contra 54,2) | ajustar o combinador em perguntas de **treino** pontuadas por um seletor que não treinou nelas; ou dobrar também o iterativo | **sem controle**; o cruzamento A→B reduz, não elimina: as duas metades são desenvolvimento |
| Construção da base | todas | repetir em HotpotQA e 2Wiki como secundárias; no MuSiQue, recorte com isca; MuSiQue-Full (T8) | parcial: a prova de conceito tem as três bases, só lexical |
| Perguntas já lidas | todas | conjunto reservado, aberto uma vez com marcas registradas | previsto no nó D do plano |
| Métrica escolhida depois de ver (conjunto exato, após o exp21) | todas | relatar recall@5 e F1 de conjunto ao lado | parcial |
| Notas cortadas nas dez melhores (conjunto B) | os 58,0 | `full_A` em `neural_checks.py` usa as vinte notas | existe; conferir o número antes de citar |

## 5. A mesma pergunta para os resultados de posto baixo

### exp27 (resíduo nulo sob evidência errada; rejeitado)

| Leitura | Rival | Controle |
|---|---|---|
| "a penalidade remove o ganho" | um peso só; pode ser dose | varrer o peso e mostrar a curva |
| "resíduo sobre base congelada perde 4 pontos para a concatenação" | base congelada carrega o dano de formato nos passos seguintes (73,5 com prefixo certo, contra 83,7 depois de corrigido); menos gradiente efetivo | fase 3 (soltar a base); medir quantos itens têm gradiente relevante (o protocolo já viu 22% dos itens com erro acima de 0,1) |
| "concatenação ganha do iterativo antigo por 7,6" | dados e agenda diferentes (o README diz) | treinar os dois com os mesmos itens |
| "robustez a prefixo errado" | prefixo errado artificial, não isca | repetir com iscas |

### exp31 (o enxerto de posto 16 guarda o ganho)

| Leitura | Rival | Controle |
|---|---|---|
| "o ganho da iteração cabe em posto 16" | qualquer delta de um ajuste curto em 1.000 perguntas é de posto baixo; não é propriedade do uso de evidência | truncar no mesmo posto o delta de um ajuste sem evidência (controle "mismatched" do exp19) e comparar a fração retida |
| idem | o que é guardado é casamento de nomes e adaptação de formato, que são simples | relatar por recorte com e sem isca; condição "só nomes" por posto (exp21 já mostra posto 2 = nível dos nomes) |
| idem | vieses e normalização entram inteiros | braço "só vieses e normalização" em cada modelo (exp19 tem "só vetores" = 36,4, perto do controle, em um modelo) |
| "a iteração é necessária" | o seletor só-pergunta nunca viu o formato com prefixo (29,6 iterando contra 55,1 em uma passada) | o controle "mismatched": 55% do ganho de recall era formato (exp19) |
| "cinco modelos" | erros correlacionados, um fornecedor, dois MiniLM-L6 | tratar como um estudo de caso, não cinco réplicas |
| "2 saltos" | 707 de 718 perguntas | exp23 (4 saltos): +4,7 [−2,3; 11,8], não demonstrado |

### exp32 (posto 16 treinado direto)

| Leitura | Rival | Controle |
|---|---|---|
| "direto passa o completo em 4 modelos" | só esse braço teve taxa escolhida entre três, e a escolhida está na borda da grade em três modelos | exp35 (registrado, não rodado) |
| idem | segunda época sobre o seletor de uma passada | o braço "continuado" controla os passos: direto − continuado +2,4 a +7,1, mas sem taxa ajustada no continuado |
| idem | posto baixo como regularização com 1.000 perguntas de treino | curva por tamanho do treino (1 mil, 4 mil, tudo) |
| "cai no ELECTRA" | posto 16 é fração menor da largura; taxa; um único modelo grande | posto proporcional à largura; mais um modelo de tamanho base |

Ponto comum aos três: **nenhum separa "usa evidência" de "usa nomes"**. Os recortes e T2 a T5 da seção 2 se aplicam aos
arquivos de resultados já salvos (têm as escolhas por pergunta), sem GPU, ao menos o recorte com isca.

## 6. As oito perguntas mais duras da banca

**1. Por que este método e não outro?**
Hoje: não temos evidência de que a árvore seja a forma certa. No MuSiQue, com notas neurais, o passo a passo ganha dela
(58,0 contra 55,2; −2,9 [−5,4; −0,4]) e a ligação livre empata (+0,6 [−1,2; 2,3]). A escolha se justifica como **família
aninhada** (unário ⊂ pares ⊂ livre ⊂ árvore; conjunto contra passo), que permite atribuir diferenças.
Decide: o desenho 2 × 2 com o mesmo codificador, grade igual e recorte por saltos.

**2. Como você sabe que seus dados apoiam "modela a cadeia de raciocínio" e não "segue nomes repetidos"?**
Hoje: não sabemos, e os dados favorecem "segue nomes". Ligações puramente lexicais sobre a nota de uma passada chegam a
58,0, acima do iterativo; com isca o ganho do iterativo some; 62% dos erros são iscas; exp19 e exp21 dizem o mesmo.
Decide: T2 (isca injetada com entidade de controle) e T4 (quebrar a cadeia), com T3 medindo o ruído.

**3. O ganho não é só porque o modelo maior tem mais parâmetros e mais treino?**
Hoje: não controlado no exp36 em rascunho.
Decide: ponte com γ = 0 reproduzindo a base, braço com ligações embaralhadas, mesmo número de atualizações.

**4. Seu comparador iterativo é forte o suficiente? O Beam Retrieval publica 79 de EM.**
Hoje: não. O nosso faz 54,2, com 1.000 perguntas de treino e modelo pequeno, sem feixe e sem ajuste de taxa. "Não perde
para o iterativo" vale só para **este** iterativo. Com 4 saltos ele ganha de nós (38,5 contra 29,6 e 25,4).
Decide: iterativo com a mesma grade, mais dados e feixe; ou restringir a afirmação ao regime de modelo pequeno e dizê-lo.

**5. O combinador foi ajustado em perguntas de desenvolvimento e o iterativo não. Isso não explica os 58 contra 54?**
Hoje: pode explicar parte. O cruzamento entre as duas metades mantém o resultado (50,9 e 56,9 sem título), mas as duas são
desenvolvimento.
Decide: ajustar o combinador só em perguntas de treino, com notas de um seletor que não treinou nelas.

**6. Por que a diferença não é acaso, ou escolha depois de ver?**
Hoje: os contrastes pareados por grupo estão certos, mas o desenho, a métrica e os recortes foram escolhidos olhando estas
perguntas. O recorte com isca foi definido hoje.
Decide: registrar marcas e recortes; abrir o conjunto reservado uma vez; correção de Holm; efeito mínimo detectável de
3,0 a 4,7 pontos no desenvolvimento.

**7. Por que não usar mais horas de GPU, ou menos GPU por mais tempo, em um modelo grande?**
Hoje: a resposta por custo é fraca. A melhor é de método: a pergunta é sobre **atribuição** (de onde vem o ganho), e
isso pede muitos braços com o mesmo codificador, o que só é viável com modelo pequeno. Apoio externo: Lu et al. 2025
mostram que um MiniLM já implementa casamento de termos; Yoon et al. 2026 mostram a perda da ponte também em
re-ranqueadores grandes e LLMs. Ponto fraco: não mostramos que o padrão se mantém em um modelo grande.
Decide: um único braço de confirmação com modelo base ou grande, só com o recorte com isca e T2.

**8. A ponte garante que o termo novo aprende a relação? E por que o exp27, que era uma ponte, falhou?**
Hoje: não garante; garante só que a base está contida. O exp27 falhou pela penalidade e pelo alvo (robustez que a métrica
não premia), não pela ponte: sem penalidade ficou 4,1 abaixo da concatenação e igual com prefixo certo. Por que a
penalidade encolheu tudo, não sabemos.
Decide: varredura do peso da penalidade; ponte treinada contra B2 (seção 3.5), com γ relatado por recorte.

## 7. A pergunta que eu defenderia agora

> Na seleção de evidências multi-salto com cross-encoders pequenos, quanto do ganho de condicionar a escolha nas outras
> passagens (iterando ou pontuando o conjunto) é propagação de nomes entre passagens, e um termo de estrutura aninhado na
> nota de uma passada, treinado contra um modelo só de ligações lexicais, produz ganho que sobrevive a iscas?

Hipóteses, cada uma com o resultado que a derruba (margens a registrar antes de rodar):

- **H1 (diagnóstico).** O ganho do iterativo sobre uma passada é menor no recorte com isca. *Cai se* a diferença dos
  ganhos tiver limite inferior acima de −5 pontos no conjunto reservado.
- **H2 (suficiência do atalho).** Uma passada mais ligações lexicais (B3) não perde para o iterativo por mais de 3 pontos
  quando ajustada só em perguntas de treino. *Cai se* o limite inferior de B3 − iterativo ficar abaixo de −3.
- **H3 (intervenção).** Injetar o nome-ponte em uma não-evidência derruba o iterativo pelo menos 5 pontos a mais que
  injetar um nome de controle. *Cai se* a diferença for menor que 5 ou o intervalo incluir zero.
- **H4 (proposta).** A ponte treinada contra B2 ganha pelo menos 4 pontos no recorte com isca sobre a mesma ponte sem
  debiasing, perdendo no máximo 3 no recorte sem isca. *Cai se* qualquer das duas marcas falhar.
- **H5 (além de nomes).** Com 4 saltos, o iterativo ganha de B3 por pelo menos 5 pontos. *Cai se* não ganhar; se passar,
  é o lugar para procurar uso de relação (T4 e T6).

H1 a H3 têm valor mesmo se H4 falhar: a tese vira "o que a seleção iterativa de fato aprende, medido com intervenções",
que é contribuição científica por si. H4 é a contribuição de método e, no meu julgamento (não calculado), tem menos de
metade de chance.

### Ordem barata de trabalho

1. Sem GPU: recorte com isca nos resultados salvos de exp26, exp27, exp31 e exp32 (têm as escolhas por pergunta).
2. Sem treinar: T2, T3, T4 e T9 sobre os pontos de controle que já existem.
3. Só depois: ponte com PoE contra B2.

## 8. Arquivos das contas de hoje

As contas estão em `prova_de_conceito/curtos/check.py` (saídas `check.json` e `check_decoy.json`), nesta pasta. Uma recontagem independente do
recorte com isca está em `decoys.py` (189 com isca, 372 sem, 140 mistas; mesma conclusão). Usam `neural_stack.py`, o clone do
repositório e a amostra pública do MuSiQue. Um núcleo, menos de um minuto.

## 9. Referências

Clark et al. 2019, arXiv 1909.03683 · He et al. 2019, arXiv 1908.10763 · Min et al. 2019, ACL P19-1416 ·
Chen e Durrett 2019, arXiv 1904.12106 · Trivedi et al. 2020, arXiv 2005.00789 · Trivedi et al. 2022, arXiv 2108.00573 ·
Tang et al. 2021, arXiv 2002.09919 · Utama et al. 2020, arXiv 2009.12303 · Mendelson e Belinkov 2021, arXiv 2109.04095 ·
Ravichander et al. 2023, Findings of EMNLP 2023 (artigo 619) · Ho et al. 2022, arXiv 2209.01824 ·
Sidiropoulos et al. 2021, arXiv 2106.08433 · Yang et al. 2025, arXiv 2411.16679 · Yao et al. 2025, EMNLP 2025 (artigo 490) ·
Wu et al. 2024 (CofCA), arXiv 2402.11924 · Lu et al. 2025, arXiv 2502.04645 · Yoon et al. 2026, arXiv 2612.06892 ·
Mukhopadhyay et al. 2026, arXiv 2607.15253.

Lido e **não** recomendado como fonte: arXiv 2604.19069 (descreve PoE como reponderação e tem números que não batem
entre resumo e tabela).
