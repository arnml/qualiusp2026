# Auditoria do texto da qualificação

**Modelo:** Claude Opus 5.6, ID `claude-opus-5-6`
**Data:** 2027-01-02. **Repositório:** `C:\code\qualiusp2026`, commit 855750a. Nada no repositório foi alterado e nenhum LaTeX foi compilado.

Os caminhos curtos (`05_results:293`) são de `quali/chapters/`, arquivo e linha. Os READMEs citados são de `experiments/`. Intervalos entre colchetes são de 95%, salvo aviso.

## Resumo

Os números que o texto apresenta estão quase todos certos. O problema é outro: o texto parou no exp23, e os experimentos seguintes mudam a tese que ele deveria defender. Há sete achados graves:

| # | Achado grave | Onde |
|---|---|---|
| G1 | O texto diz que o exp22 não tem resultado. Tem, e foi rejeitado. | 1.1 |
| G2 | O plano propõe como futuro o treino direto em posto baixo, que já foi feito em parte (exp32). | 1.1 |
| G3 | “O enxerto não superou a seleção única em nenhum dos três conjuntos” depende da métrica. Em conjunto exato, o exp31 mostra ganho em cinco modelos. | 2.1 |
| G4 | O título afirma uma habilidade de seguir cadeias que o próprio texto diz não ter demonstrado. | 2.1 |
| G5 | A aplicação proposta usa posto 2, que os resultados do texto mostram ser sobretudo reparo de dano. | 2.1 |
| G6 | A medida principal (recuperação) chega a 88–102% num seletor que ignora a evidência, e mesmo assim lidera o resumo, as contribuições e as conclusões. | 3.1 |
| G7 | Faltam os resultados centrais mais recentes: iscas (exp37, 38 e 39) e os exp25 a 34. | 4.1 |

**Recomendação.** Reescrever em torno da pergunta “o que o treino com evidência anterior ensina: formato, nome ou relação?”. As iscas passam a ser o resultado principal, e a compacidade vira um capítulo de apoio. Antes disso, são necessárias três decisões do autor e da orientação: eixo e título, métrica principal e conjunto de confirmação (seção 7).

## 1. Correção

### 1.1 Erros e afirmações vencidas

| Gravidade | Onde | O que o texto diz | O que a fonte diz |
|---|---|---|---|
| **Grave (G1)** | `06_plan:75`, `A_experiment_index:38`; também `06_plan:4`, `:153`, `:187` | O exp22 não tem resultados, e os contrastes com nomes intercalados são trabalho futuro. | exp22: **rejeitado**. Ganhos de −1,1 [−2,7; 0,5], −0,1 [−0,3; 0,1] e 0,0 pontos (IC 99,17%); nenhum chega aos 10 registrados. |
| **Grave (G2)** | `06_plan:50`, `:61`, `:152`, `:188` | Treinar LoRA de postos 2, 8 e 16 é estudo futuro. | exp32 treinou o **posto 16** direto sobre o seletor de seleção única. Fica a até 3 pontos do modelo completo em 4 de 5 modelos; na ELECTRA, −4,3 [−6,3; −2,3], inconclusivo. A afirmação geral **não foi estabelecida**. Só esse braço teve a taxa de aprendizado ajustada. O exp35, que iguala o ajuste, está registrado e não foi rodado. Postos 2 e 8 não foram testados. |
| Médio | `06_plan:124` | “About fourteen” testes primários registrados, “one per experiment and two in experiment 19”. | A contagem não fecha. Só os exp6 a 19 dão 15 por essa regra; o exp20 registra 3 testes e o exp21 outros 3; depois vêm os exp22, 23, 25–27, 31–34 e 37–39. `HYPOTHESES.md` diz “about twelve” e também está velho. |
| Médio | `04_method:244` | “Every citation was checked against its official source.” | `BIB_PUBLISHED_VERSIONS.md` diz que páginas da ICLR não foram abertas. `bibli.bib:546` e `:575` dizem “venue per arXiv comments”, e a entrada de Liu et al. diz que a página da PMLR não foi achada. |
| Médio | `04_method:244` | A partir do exp12, todo protocolo teve revisão de um segundo modelo antes de rodar. | Não há arquivo de revisão do exp33 em `experiments/reviews/`. |
| Médio | `04_method:240` | “Experiments 6–22 have prospective protocols.” | O exp23 já está no texto e tem protocolo. O apêndice diz “6 onward”. |
| Médio | `05_results:279`, `:284` e figura da arquitetura | O enxerto muda atenção, *feed-forward* e embeddings. | `exp11_iteration_rank/graft.py` também muda o *pooler* (384×384) e a cabeça de classificação. Matrizes cuja menor dimensão não passa de r entram inteiras. |
| Médio | `06_plan:104-106`, `:188` | A retirada dos componentes principais será feita. | O exp21 já mediu “completo sem os 2 primeiros”: 60,2%, ou −4,5 [−9,5; 0,4] contra o nível sem dano. O texto não cita. A linha do posto 32 do exp21 também sumiu da tabela, embora o método fale em postos até 64. |
| Médio | `06_plan:125` e `04_method:44`, `05_results:202` | Só há uma arquitetura, e a transferência ficaria dentro dela. | exp31 e exp32 usaram cinco *cross-encoders*, inclusive TinyBERT-L2 e ELECTRA-base. Continua verdadeiro só para os exp11 a 23 e 37 a 39. |
| Médio | `03_related_work:29` | “Two recent preprints”, um deles o GBR. | O arXiv do GBR informa aceite na AAAI 2027. Além disso, o texto omite o controle mais relevante desse artigo: nome-ponte certo contra o de outra pergunta. |
| Menor | `05_results:174` | Diferença de 34,2. | A tabela arredondada dá 69,8 − 35,7 = 34,1. É arredondamento; acrescente uma nota. |
| Menor | `01_introduction:57` | O Capítulo 6 “tests transfer”. | O plano só traz a transferência como extensão opcional. |

### 1.2 O que conferi e bateu

- **Recalculado por mim a partir dos resultados salvos:**
  - exp12: 0,7475 / 0,7075 / 0,4075 / 0,7025 e recuperação de 86,8%.
  - `05_results:293`: +0,052 no geral; +0,078 em três saltos; +0,139 em quatro; e +0,066 em dois saltos com corte |gold|+1 (meu intervalo: [0,025; 0,106]; o texto: [0,026; 0,106]).
- **Comparado com os READMEs ou JSONs:** exp2, 7 a 11 e 13 a 23; tabelas de controles, de dissociação, do benefício por posto, de papéis, de F1 e do roteador; intervalos por grupos ligados; somas da tabela de computação.
- **Trabalhos citados (pelo resumo do artigo):** Min et al. 2020 (0,28 → 0,73), PAWS (<40% → 85%), Ralev et al. (8–9%), Arditi et al. (13 modelos). O texto omite que Ralev et al. relatam quedas de até 40% em modelos médios.

### 1.3 O que não conferi

- As demais afirmações atribuídas a artigos, contra o texto completo deles.
- A origem dos 99,5% / 0,3% sobre ocorrência do nome: não a localizei.
- Pesos e treinos: nada foi reexecutado.
- `experiments/EXPERIMENTS.md` inteiro e os READMEs dos exp01, 03, 04 e 05. Não confrontei com eles as linhas do apêndice sobre os exp1, 3, 4 e 5.
- A paginação e a aparência do PDF.

## 2. Contradições

### 2.1 Graves

**G3. Utilidade: o resultado muda com a métrica.**
- `01_introduction:47` diz que o enxerto não superou a seleção única em nenhum dos três conjuntos. Os resumos dizem que a questão “remains open”.
- A Tabela de benefício por posto (`05_results:180-189`) dá recall@5 de 86,4 no posto 2, e o texto dá 85,2 na seleção única. É só a estimativa pontual, mas já contradiz a frase.
- O exp31 mede o **conjunto exato** de evidências em 718 perguntas, 707 de dois saltos. O modelo completo supera a seleção única em 11,8 a 26,0 pontos nos cinco modelos. O posto 16 fica a até 1,6 ponto do completo em todos. O posto 2 ainda ganha 6,9 a 23,5 pontos sobre a seleção única.
- Recalculei as duas métricas nas mesmas 1.017 perguntas do exp14 (semente 0, exploratório, perguntas tratadas como independentes):

| Corte | Todas | 2 saltos | 3 saltos | 4 saltos |
|---|---:|---:|---:|---:|
| recall@5 | +5,2 [2,2; 8,2] | +0,9 [−2,7; 4,5] | +7,8 [2,5; 13,7] | +13,9 [4,2; 22,9] |
| conjunto exato (k = nº de suportes) | +11,5 [8,2; 14,9] | +10,6 [6,0; 14,9] | +9,6 [3,1; 16,1] | +18,1 [9,6; 26,5] |

O texto precisa de um parágrafo que concilie as duas medidas. Com cinco vagas para dois parágrafos, o recall@5 esconde a melhora na ordem. O conjunto exato supõe k conhecido, o que não existe em uso real. E a troca de métrica veio depois de ver dados: isso precisa ser dito.

**G4. Título.** “Chain-Following as a Low-Rank Skill” (`main.tex:25`). Em `01_introduction:24`, o texto reserva *chain-following* para o nível da relação e diz que os testes não o mostram. Pior, `01_introduction:16` define o mesmo termo de outro modo, como o uso das passagens anteriores. O título precisa mudar, e o termo precisa de uma só definição.

**G5. Aplicação proposta com posto 2.** `01_introduction:40`, `06_plan:11` e as figuras `hypothesis` e `pipeline` propõem um adaptador de posto 2. Os resultados dizem o contrário:
- exp21: posto 2 fica 6,1 pontos abaixo do completo com a evidência correta; o posto 16 recupera 5,4 deles.
- exp23: em quatro saltos, posto 2 perde 5,2 [−8,9; −1,1] para o completo; posto 16 fica a até 3 pontos.

Se a aplicação continuar no texto, o adaptador deve ser de posto 16, e o texto deve dizer que o sistema completo não foi testado.

### 2.2 Médias

- **Mesmo contraste, dois valores.** Contra o controle sem evidência, o ganho do posto 2 é +1,2 e não significativo em `01_introduction:49` (exp19), e +7,9 no resumo (exp21). O do completo é +7,9 no exp19 e 14,1 no exp21. São amostras diferentes, mas o texto não explica a distância.
- **Resumo seletivo das amostras de utilidade.** O resumo cita +0,040, +0,052 e +0,022. Omite o exp19 (+1,6 [−2,9; 6,2]) e o exp21 (+3,4 [0,2; 6,8]).
- **“Não se sabe se o posto 2 preserva esses ganhos”** (`00_abstract:7` e `:20`). O exp23, que já está no texto, mostra que o posto 2 perde recall contra o completo em quatro saltos. O que continua aberto é o ganho sobre a seleção única.
- **Hipótese e conclusão desalinhadas.** A hipótese é “ao menos 80%” (`01_introduction:35`), mas a regra do exp12 exigia só limite inferior acima de 50%. O intervalo [77,7; 95,8] inclui valores abaixo de 80%; o próprio texto admite isso no Capítulo 5.
- **Plano de confirmação inviável** (`06_plan:112`). Ele reserva perguntas de treino do MuSiQue “não usadas”. Pelos registros, não restam perguntas de treino ainda sem pontuação. As 431 reservadas no exp39 são quase todas de dois saltos, e 221 delas treinaram o modelo do exp27.
- **Documentos internos em desacordo.** `RESTRUCTURE_OUTLINE` e `CLAIMS_PROPOSAL` (28–29/12) propõem o eixo “o treino ensina, o enxerto guarda”. `research/tese_2027_01/` e `esboco.md` propõem o eixo de nomes e iscas. É preciso escolher.

## 3. Rigor

### 3.1 Grave

**G6. A recuperação não mede o que o leitor vai entender.**
- O denominador é o colapso do controle quando recebe evidência que nunca viu no treino (70,75% → 40,75%). Ignorar a evidência “recupera” 88 a 102%. O texto admite isso, mas ainda abre com 86,8%, 97,1% e 89,5%.
- A hipótese foi formulada **depois** do exp12 (`01_introduction:35`). Está declarado, mas continua sendo hipótese pós-resultado, e não deve aparecer como hipótese de trabalho confirmada pelo mesmo experimento.
- O limiar de 80% não é justificado, e a regra de rejeição (limite superior abaixo de 80%) quase nunca rejeitaria.
- **Correção:** relatar primeiro o ganho sobre o controle **sem** evidência e sobre a seleção única. A recuperação vira medida secundária de compacidade, sempre ao lado do valor de referência “ignorar a evidência”.

### 3.2 Médios

1. **Multiplicidade.** Não há correção para a série. Falta uma tabela única de testes registrados, com regra, resultado e o que sobrevive à correção dentro de cada família.
2. **Dependência entre perguntas.** Várias conclusões tratam perguntas que compartilham subperguntas como independentes. Por grupo, a utilidade principal dá [−0,011; 0,094], e a diferença de F1 na ordem do próprio seletor deixa de excluir zero ([−0,004; 0,124]). O intervalo por grupo deve ser o principal, com o registrado ao lado.
3. **Rótulo “C” generoso demais** (`05_results:407-427`). “C (57,6%), mas não melhor que o controle” e “C como registrado, não robusto” confundem o teste com a afirmação. Use duas colunas: *regra registrada* (passou ou não) e *o que se afirma*.
4. **Sementes.** A maioria dos enxertos usa uma semente, e os controles aleatório e de ruído são um sorteio cada, no conjunto de ajuste. Está declarado; falta dizer quais afirmações dependem disso.
5. **Linha de base iterativa fraca.** 1.000 perguntas, uma época, decodificação gulosa, sem feixe. Não há comparação com Beam Retrieval na mesma escala, nem com uma regra simples de nomes ou com EGR. A taxa de aprendizado não foi ajustada igualmente.
6. **Reuso de dados.** Os exp37 a 39 pontuam perguntas já pontuadas. São diagnóstico, não confirmação.
7. **Lacuna de novidade** (`03_related_work:29`, “We found no study…”). Falta discutir MECS (CIKM 2026), MAG, EGR, S²LMR, GRITHopper e o controle de ponte trocada do GBR. Sem registro da busca (consultas, data, bases), a frase deve ser mais modesta.
8. **Uso de IA** (`04_method:244`). Diz “coding, analysis and drafting”. `AI_USE.md` descreve mais: rascunho de protocolos, execução de experimentos, análise e relatórios. A banca precisa ver isso com clareza, e também o que o autor verificou.
9. **Iscas que podem ser evidência.** Rótulos de modelo marcam 351 das 2.000 iscas como utilizáveis. No treino do exp39, 51 de 626 negativas inseridas respondem ao passo treinado ou a um posterior, contra 5 no controle. São rótulos de IA: falta conferência humana de uma amostra.
10. **Termos sem definição antes do uso:** “bridge names only”, conjunto exato, isca, grupos ligados, k dado. O reordenador público de 568M (`04_method:182`) não tem nome nem citação.

### 3.3 Perguntas que a banca faria

1. Se ignorar a evidência recupera o mesmo, o que os 86,8% demonstram?
2. Por que recall@5, e não o conjunto exato? Quando a métrica foi escolhida?
3. O seletor segue a cadeia ou só casa nomes? O que o distinguiria?
4. Se treinar direto em posto 16 quase iguala o completo, para que extrair o enxerto?
5. Por que treinar com iscas não ajudou? A dose (3,5% dos pares) foi baixa demais?
6. O braço “tudo negativo, sem marca” do exp39 ganhou 5,4 pontos. Foi pelas iscas ou por ter cerca de 2,5 vezes mais pares?
7. Quantos testes foram feitos, e quais sobrevivem à correção?
8. O que foi feito pela IA e o que foi feito e conferido pelo autor?
9. Com que dados inéditos será a confirmação?
10. Por que um modelo de 22,7M, e não um reordenador atual?

## 4. Estrutura

### 4.1 O que existe e o que falta

O texto tem cerca de 20 mil palavras: introdução, fundamentos, trabalhos relacionados, método, resultados, plano com ameaças e cronograma, e índice de experimentos.

**Grave (G7). Faltam os resultados que hoje sustentam a tese:**

| Exp. | Resultado | Estado |
|---|---|---|
| 25, 26 | Resposta-ponte anotada: +13,4 [9,4; 17,4] contra a pergunta sozinha, mesmo modelo. Não supera as próprias escolhas do seletor (−2,7 [−6,9; 1,5]). | Exploratório |
| 27 | Correção treinada para ser nula com evidência errada: −16,0 [−20,4; −11,6]. | Rejeitado |
| 31 | Posto 16 mantém o ganho em conjunto exato nos cinco modelos. | Confirmado |
| 32 | Posto 16 treinado direto: 4 de 5 modelos. | Não estabelecido |
| 33, 34 | Espaço para reparar escolhas erradas: 4,6 e 4,2 pontos, abaixo dos 5 registrados. | Não passou |
| 37 | Escrever o nome-ponte numa passagem que não é evidência custa 2,4 pontos [1,7; 3,1]. Efeito de 5 pontos rejeitado; a outra marca ficou indefinida. | Não passou |
| 38 | Iscas com o nome da cadeia custam 7,8 pontos [5,8; 10,1]; só renomear as iscas, 6,4 [4,1; 9,0]. | **Confirmado** |
| 39 | Pôr as iscas entre as negativas: −1,4 [−3,1; +0,2] contra o controle de palavras em comum. | **Rejeitado** nessa dose |

Os exp24, 29, 30, 35 e 36 não foram rodados, e o índice deve dizer isso. `EXPERIMENT_MAP.md` também para no exp23 e não cita o 22.

**Médio. Faltam também:** seção explícita de objetivos e justificativa; cronograma com datas (hoje são “meses após o exame”); riscos e alternativas do plano; publicações decorrentes (o artigo do BRACIS); declaração de uso de IA em lugar visível; listas de figuras, tabelas e siglas; e pelo menos um gráfico de dados.

### 4.2 Regras da USP e do programa

Fonte aberta hoje: [FAQ do PPGEE](https://ppgee.poli.usp.br/pb/faq/).

- O exame tem monografia e exposição oral sobre o projeto, além da análise do histórico.
- No mestrado, avalia-se a relevância do tema, a viabilidade com o cronograma e a capacidade de executar o projeto.
- Inscrição em até 18 meses da primeira matrícula regular. Bolsistas seguem o termo de compromisso.
- **70% dos créditos** já integralizados na data do exame.
- Banca de três doutores, um deles o orientador, mais um suplente, aprovada pela CCP.
- A FAQ não fixa idioma nem resumo para a qualificação. A exigência de título, resumo e palavras-chave em português e inglês aparece para dissertações e teses.

**Consequência:** viabilidade e cronograma são critérios de avaliação, e são as partes mais desatualizadas do texto.

**Não conferido:** a Res. CoPGr 7658/2019, regulamento que `RESEARCH_NOTES.md` aponta como vigente, que não localizei. As [normas de 2011](https://ppgee.poli.usp.br/wp-content/uploads/sites/92/2014/04/Normas-PPGEE-2011.pdf) listam objetivo, justificativa, metodologia, cronograma, revisão bibliográfica e sumário estruturado, mas foram substituídas. **Suposições minhas, sem fonte aberta hoje:** limite de palavras do resumo, listas obrigatórias e aceitação de texto em inglês. Confirmar com a secretaria.

### 4.3 Sumário proposto

| Capítulo | O que afirma | O que muda |
|---|---|---|
| **1. Introdução** | Problema, objetivos, justificativa, três perguntas e contribuições. P1: quando a seleção iterativa ajuda? P2: o que o treino ensina (formato, nome ou relação)? P3: quão compacta é a mudança? | Sai a hipótese dos 80% como eixo. Entram objetivos e justificativa. |
| **2. Fundamentos** | Seleção de evidência, *cross-encoder*, métricas, SVD e posto. | Encurtar SVD. Definir conjunto exato, isca e grupo ligado. |
| **3. Trabalhos relacionados** | Atalhos por nome; seleção iterativa; nomes-ponte; atualizações compactas. | Entram GBR (com o controle), MECS, MAG, EGR, S²LMR e mitigação de vieses. |
| **4. Método** | Modelos comparados, dados e seu reuso, métricas, estatística, protocolo. | Tabela de conjuntos com “já pontuado em”. Regras de teste numa só tabela. |
| **5. Resultados** | | |
| 5.1 Quando iterar ajuda | O ganho é incerto em recall@5 e claro em conjunto exato. | exp12, 13, 23, 31 |
| 5.2 Conteúdo além do formato | Treinar com evidência certa supera a evidência trocada em 19,3 pontos. | exp18, 19, 25, 26 |
| 5.3 A relação não foi demonstrada | Papéis no acaso; contrastes ensinam só em parte; nomes intercalados não resolvem. | exp19, 20, 22 |
| 5.4 Nomes e iscas | Iscas com o nome da cadeia custam 7,8 pontos. | exp37, 38 |
| 5.5 Treinar contra iscas | Não funcionou nessa dose. | exp39, com o limite do braço sem marca |
| 5.6 Compacidade | Posto 2 repara; posto 16 guarda o benefício; o treino direto chega perto. | exp12, 16, 17, 21, 31, 32 |
| 5.7 Respostas e custo | F1 em três ou mais saltos; roteador por benefício. | exp14, 15 |
| 5.8 Síntese | Tabela de até 10 afirmações. | Hoje são 21 linhas. |
| **6. Plano** | Confirmação, estudos restantes, riscos, ameaças, cronograma com datas, sumário da dissertação. | Sai tudo o que já foi feito. |

**Para apêndice:** índice dos exp1 a 39; economia de tokens no HotpotQA e parada adaptativa (exp2, 7, 8, 10); posto com dados não pareados e perfil por camada (exp11); auditoria do HotpotQA; roteador por número de saltos; exp27, 33 e 34 em um parágrafo cada; custo computacional; uso de IA detalhado.

## 5. Qualidade

- **Médio. Resumos densos demais.** Contei cerca de 496 palavras no resumo e 512 no abstract, com mais de dez resultados numéricos cada. Alvo sugerido: 250 a 300 palavras e três ou quatro números. Os dois textos também não são equivalentes: o abstract define a pergunta central e a métrica, e o resumo não.
- **Médio. Nenhum gráfico de dados.** Só há diagramas. Três bastam: benefício por posto (exp21), ganho por modelo (exp31) e a tabela 2×2 das iscas (exp38).
- **Médio. Capítulo 5 sem hierarquia.** Resultados registrados, exploratórios e recontagens aparecem no mesmo parágrafo. Comece cada seção com a resposta em uma frase, depois o teste registrado, depois o exploratório.
- **Médio. Parágrafos com muitos números** (`05_results:277`, `:293`; `01_introduction:47-52`). Passe os números para tabelas.
- **Menor.** As figuras `hypothesis` e `pipeline` repetem quase o mesmo desenho; fique com uma.
- **Menor.** “Control” designa pelo menos três modelos. Use sempre Sel-Question, Sel-Mismatched e Sel-Evidence.
- **Menor.** Em `main.tex`, `\data{2026}` está velho, e o departamento e “Prof. Dr.” estão em português num texto em inglês. Confirmar como a folha de rosto deve ficar.

## 6. Bibliografia

Das 68 entradas citadas, 59 já constavam como publicadas na `bibli.bib` e 9 como preprint. Conferi as 68 na página oficial, no Crossref ou no arXiv, salvo duas marcadas “não conferido”.

**O que muda:**
1. **Médio:** `yoon2026gbr` foi aceito na AAAI 2027. Era preprint na `bibli.bib`.
2. **Médio:** `liu2026…` já tem volume e páginas na PMLR.
3. **Menor:** `li2018intrinsic` e `ilharco2023taskarithmetic` já podem citar a página da ICLR em vez do comentário do arXiv.
4. **Menor:** faltam links em `panigrahi2023…` e `3495724.3496517`, e três entradas têm páginas que divergem do Crossref.

Restam oito preprints: Altaf, Nijasure, Nogueira, Ralev, Soligo, Turner, Wang (FilCo) e Wu. Não achei versão em anais de nenhum deles, mas uma busca sem resultado não prova que ela não exista. Para Altaf, Nogueira e Wu, olhei hoje só a página do arXiv.

| Chave | linha em `bibli.bib` | Versão publicada? O que fazer | Link |
|---|---:|---|---|
| `yoon2026gbr` | 1315 | **MUDAR.** O arXiv (v1, 4/12/2026) informa “accepted to AAAI 2027, Main Technical Track”; o arXiv é a versão estendida. Não procurei a página da AAAI. Citar como aceito (no prelo), com o arXiv, até haver anais. | https://arxiv.org/abs/2612.06892 |
| `liu2026unifieddefinitionhallucinationits` | 93 | **MUDAR.** Já está na PMLR: v. 306, p. 171298–171314. A nota “PMLR proceedings entry not located” ficou velha. | https://proceedings.mlr.press/v306/liu26gu.html |
| `li2018intrinsic` | 541 | Sim, ICLR 2018 confirmada no site da conferência. Trocar a nota “venue per arXiv comments” e a url. | https://iclr.cc/virtual/2018/poster/122 |
| `ilharco2023taskarithmetic` | 570 | Sim, ICLR 2023 confirmada no site da conferência. Trocar a nota e a url. | https://iclr.cc/virtual/2023/poster/12254 |
| `asai2024selfrag` | 831 | Sim. Anais da ICLR 2024 abertos ao público; preferir este link ao OpenReview. | https://proceedings.iclr.cc/paper_files/paper/2024/hash/25f7be9694d7b32d5cc670927b8091e1-Abstract-Conference.html |
| `xu2024recomp` | 267 | Sim. Idem, ICLR 2024. | https://proceedings.iclr.cc/paper_files/paper/2024/hash/bda88ed2892f5e61c9a9bf215c566913-Abstract-Conference.html |
| `chirkova2025provence` | 258 | Sim. Idem, ICLR 2025. | https://proceedings.iclr.cc/paper_files/paper/2025/hash/5e956fef0946dc1e39760f94b78045fe-Abstract-Conference.html |
| `panigrahi2023skilllocalization` | 459 | Sim, PMLR 202:27011–27033. Falta a url na entrada. | https://proceedings.mlr.press/v202/panigrahi23a.html |
| `3495724.3496517` | 17 | Sim, NeurIPS 2020. Falta a url; trocar a chave numérica e tirar o resumo colado na entrada. | https://proceedings.neurips.cc/paper_files/paper/2020/hash/6b493230205f780e1bc26945df7481e5-Abstract.html |
| `ralev2026compositional` | 1281 | Só workshop (a busca indica SciForDL, ICLR 2026). Não achei versão em anais. Manter como preprint (v1) e citar o workshop depois de abrir a página. | https://arxiv.org/abs/2604.16351 |
| `altaf2026noisebaseline` | 1013 | Preprint. Versão mais nova: v2. | https://arxiv.org/abs/2610.22438 |
| `nijasure2025howrelevance` | 1185 | Preprint (“Extended Abstract”). Versão mais nova: v3, cujo título no HTML é “A Mechanistic Analysis of LoRA…”; a página do arXiv mantém “Interpreting LoRA…”. Há trabalho publicado de autores em comum, já citado (perlman2026emergence). | https://arxiv.org/abs/2504.08780 |
| `nogueira2019passage` | 1084 | Preprint (v5). O texto já pode se apoiar em Dai e Callan (SIGIR 2019). | https://arxiv.org/abs/1901.04085 |
| `soligo2025convergent` | 1002 | Preprint (v2). Trabalho relacionado publicado: “Emergent Misalignment is Easy, Narrow Misalignment is Hard”, ICLR 2026 (arXiv 2602.07852). Só troque se ele sustentar a frase citada; não conferi isso. | https://arxiv.org/abs/2506.11618 |
| `turner2025modelorganisms` | 991 | Preprint (v1); só pôster de workshop na ICML 2025. | https://arxiv.org/abs/2506.11613 |
| `wang2023filco` | 820 | Preprint (v1). Não achei venue. | https://arxiv.org/abs/2311.08377 |
| `wu2026switchir` | 1274 | Preprint (v1, 11/11/2026), sem venue no arXiv. | https://arxiv.org/abs/2611.15417 |
| `aghajanyan2021intrinsic` | 550 | Sim. Entrada correta. | https://aclanthology.org/2021.acl-long.568/ |
| `arditi2024refusal` | 395 | Sim. Entrada correta. | https://proceedings.neurips.cc/paper_files/paper/2024/hash/f545448535dfde4f9786555403ab7c49-Abstract-Conference.html |
| `bajaj2016msmarco` | 1095 | Sim, mas em workshop (CoCo@NIPS 2016, CEUR-WS 1773). | https://ceur-ws.org/Vol-1773/ |
| `biderman2024loralearnsless` | 615 | Sim, TMLR (consta no índice oficial). | https://jmlr.org/tmlr/papers/index.html |
| `card2020power` | 918 | Sim. Entrada correta. | https://aclanthology.org/2020.emnlp-main.745/ |
| `cover2005elements` | 1387 | Livro; DOI confere no Crossref. | https://doi.org/10.1002/047174882X |
| `dai2019deeper` | 1241 | Sim. Entrada correta. (Crossref) | https://doi.org/10.1145/3331184.3331303 |
| `dror2018hitchhiker` | 1140 | Sim. Entrada correta. | https://aclanthology.org/P18-1128/ |
| `eckart1936approximation` | 1196 | Sim. Entrada correta. (Crossref: Psychometrika 1, 211–218) | — |
| `efron1979bootstrap` | 1129 | Sim. Entrada correta. (Crossref: Ann. Statist. 7, 1–26) | — |
| `gargiulo2025tsv` | 929 | **Não conferido**: a página da CVF devolveu erro 403. A entrada diz CVPR 2025, p. 18695–18705. | — |
| `golub2013matrix` | 1207 | Livro. **Não conferido**: a página da editora devolveu erro 403. | — |
| `ho2020twowiki` | 1061 | Sim. Entrada correta. | https://aclanthology.org/2020.coling-main.580/ |
| `hu2022lora` | 561 | Sim, ICLR 2022 confirmada no site da conferência. | https://iclr.cc/virtual/2022/poster/6319 |
| `jiang2019shortcuts` | 1331 | Sim. Entrada correta. | https://aclanthology.org/P19-1262/ |
| `jiang2024longllmlingua` | 276 | Sim. Entrada correta. | https://aclanthology.org/2024.acl-long.91/ |
| `joshi2022counterfactual` | 1306 | Sim. Entrada correta. | https://aclanthology.org/2022.acl-long.256/ |
| `khattab2021baleen` | 733 | Sim. Entrada correta. | https://proceedings.neurips.cc/paper_files/paper/2021/hash/e8b1cbd05f6e6a358a81dee52493dd06-Abstract.html |
| `lavado2027noisegate` | 132 | Sim (LNCS, p. 454–468; on-line em 2/10/2026). Explicar por que o ano é 2027 num evento de 2026. | https://doi.org/10.1007/978-3-032-39892-5_30 |
| `lu2025pathway` | 670 | Sim. O Crossref dá p. 25536–25558 e a entrada dá 25525–25547: conferir no PDF da Anthology. | https://aclanthology.org/2025.emnlp-main.1297/ |
| `mccoy2019hans` | 1349 | Sim. Entrada correta. | https://aclanthology.org/P19-1334/ |
| `mcnemar1947` | 1118 | Sim. Entrada correta. (Crossref: Psychometrika 12, 153–157) | — |
| `min2019compositional` | 1340 | Sim. Entrada correta. | https://aclanthology.org/P19-1416/ |
| `min2020syntactic` | 1288 | Sim. Entrada correta. | https://aclanthology.org/2020.acl-main.212/ |
| `mirsky1960symmetric` | 1219 | Sim. Entrada correta. (Crossref: Q. J. Math. 11, 50–59) | — |
| `nemhauser1978submodular` | 1376 | Sim. Entrada correta. (Crossref) | https://doi.org/10.1007/BF01588971 |
| `nosek2018preregistration` | 1152 | Sim. Entrada correta. (Crossref: PNAS 115, 2600–2606) | — |
| `perlman2026emergence` | 681 | Sim, Findings of EMNLP 2026. O DOI sem “/v1/” está certo: é o que a Anthology mostra e ele resolve. | https://aclanthology.org/2026.findings-emnlp.1948/ |
| `pmlr-v119-guu20a` | 1 | Sim. Entrada correta. Trocar a chave. | https://proceedings.mlr.press/v119/guu20a.html |
| `rau2022complexnlp` | 1367 | Sim. Entrada correta. (Crossref) | https://doi.org/10.1145/3539813.3545144 |
| `reimers2019sentence` | 80 | Sim. O Crossref dá p. 3980–3990 e a entrada dá 3982–3992: conferir no PDF da Anthology. | https://aclanthology.org/D19-1410/ |
| `rudelson2007sampling` | 1230 | Sim. Entrada correta. (Crossref: J. ACM 54, art. 21) | https://doi.org/10.1145/1255443.1255449 |
| `shi2023distracted` | 1173 | Sim. Entrada correta. | https://proceedings.mlr.press/v202/shi23a.html |
| `shuttleworth2025illusion` | 624 | Sim. As páginas da entrada batem com os anais da NeurIPS; o Crossref difere. | https://proceedings.neurips.cc/paper_files/paper/2025/hash/ff541950d1e885af90f523571564a401-Abstract-Conference.html |
| `sun2025dynamicrag` | 862 | Sim. As páginas da entrada batem com os anais da NeurIPS; o Crossref difere. | https://proceedings.neurips.cc/paper_files/paper/2025/hash/f69d2246a85e28c3e63dee3daf8d4af8-Abstract-Conference.html |
| `taguchi2025adaptivek` | 321 | Sim. O Crossref dá p. 20116–20141 e a entrada dá 20105–20130: conferir no PDF da Anthology. | https://aclanthology.org/2025.emnlp-main.1017/ |
| `trivedi2020dire` | 1322 | Sim. Entrada correta. | https://aclanthology.org/2020.emnlp-main.712/ |
| `trivedi2022musique` | 907 | Sim. Entrada correta. | https://aclanthology.org/2022.tacl-1.31/ |
| `trivedi2023ircot` | 744 | Sim. Entrada correta. | https://aclanthology.org/2023.acl-long.557/ |
| `vasani2025phlora` | 527 | Sim. Entrada correta. (Crossref, p. 1992–1999) | https://doi.org/10.18653/v1/2025.findings-ijcnlp.125 |
| `vaswani2017attention` | 1163 | Sim. Entrada correta. | https://proceedings.neurips.cc/paper_files/paper/2017/hash/3f5ee243547dee91fbd053c1c4a845aa-Abstract.html |
| `wang2020minilm` | 1073 | Sim. Entrada correta. | https://proceedings.neurips.cc/paper_files/paper/2020/hash/3f5ee243547dee91fbd053c1c4a845aa-Abstract.html |
| `weller2024nevir` | 1358 | Sim. Entrada correta. | https://aclanthology.org/2024.eacl-long.139/ |
| `wollschlager2025geometry` | 1261 | Sim. Entrada correta. | https://proceedings.mlr.press/v267/wollschlager25a.html |
| `xiong2021mdr` | 300 | Sim. Entrada correta. | https://iclr.cc/virtual/2021/poster/2806 |
| `yadav2023ties` | 579 | Sim. Entrada correta. | https://proceedings.neurips.cc/paper_files/paper/2023/hash/1644c9af28ab7916874f6fd6228a9bcf-Abstract-Conference.html |
| `yang2018hotpotqa` | 1049 | Sim. Entrada correta. | https://aclanthology.org/D18-1259/ |
| `yoon2024compact` | 851 | Sim. Entrada correta. | https://aclanthology.org/2024.emnlp-main.1194/ |
| `zhang2019paws` | 1297 | Sim. Entrada correta. | https://aclanthology.org/N19-1131/ |
| `zhang2024beamretrieval` | 309 | Sim. Entrada correta. | https://aclanthology.org/2024.naacl-long.96/ |
| `zhuang2024efficientrag` | 755 | Sim. Entrada correta. | https://aclanthology.org/2024.emnlp-main.199/ |

### Referências a considerar

| Trabalho | Estado verificado | Por quê |
|---|---|---|
| MECS, “State-Conditioned Evidence Coalition Selection…” | Publicado, CIKM 2026, p. 1940–1951: https://doi.org/10.1145/3799682.3840801 | Concorrente direto |
| GRITHopper (`erker2026grithopper`, já na bib) | Publicado, EACL 2026: https://aclanthology.org/2026.eacl-long.5/ | Recuperação multissalto sem decomposição |
| HippoRAG 2, “From RAG to Memory” | Publicado, ICML 2025: https://proceedings.mlr.press/v267/gutierrez25a.html | Ligação por entidades |
| Clark et al., “Don’t Take the Easy Way Out” | Publicado, EMNLP 2019: https://aclanthology.org/D19-1418/ | Mitigação de vieses conhecidos |
| He et al., DRiFt | Publicado, workshop DeepLo 2019: https://aclanthology.org/D19-6115/ | Próximo do exp27 |
| Sagawa et al., “Distributionally Robust Neural Networks…” | Consta na lista da ICLR 2020; preprint: https://arxiv.org/abs/1911.08731 | Grupos difíceis, como as iscas |
| MAG | Preprint v1: https://arxiv.org/abs/2612.37124 | Recuperação e seleção integradas |
| S²LMR | Preprint v1: https://arxiv.org/abs/2611.28995 | Seleção sequencial |
| Title Anchors; TitleBridge | Preprints v1: https://arxiv.org/abs/2612.36692 e https://arxiv.org/abs/2612.45681 | Títulos como ponte |
| Shortcuts in the Tail | Workshop da ICML 2026, v2: https://arxiv.org/abs/2606.07596 | Atalhos e truncamento por SVD |
| EGR, Evidence Graph Reranking | Preprint SSRN; o DOI consta no Crossref: https://doi.org/10.2139/ssrn.7703822 | Linha de base sem treino |

Também já estão na `bibli.bib`, não são citados e vêm ao caso: `asai2020pathretriever`, `jain2025contextualutility` e `schlatt2025setencoder`. Das 126 entradas, 58 não são citadas. Isso não afeta o PDF, mas vale limpar chaves e comentários.

## 7. Plano de reescrita em fases

| Fase | O que fazer | Pronto quando | Depende de |
|---|---|---|---|
| **0. Decisões** | Responder às decisões abaixo. | As respostas estão escritas num arquivo do repositório. | **Autor e orientação** |
| **1. Sincronizar os fatos** | Atualizar `EXPERIMENT_MAP`, `HYPOTHESES` e o índice até o exp39. Corrigir a seção 1.1. Montar a tabela de testes registrados. | Cada experimento tem um estado único e igual em todos os arquivos. Nenhum estudo feito aparece como futuro. | Nada; pode começar já |
| **2. Bibliografia** | Aplicar a seção 6, primeiro na `bibli.bib` da raiz e depois na cópia em `quali/`. Ler MECS, GBR, MAG e EGR por inteiro. | Toda entrada tem link oficial ou a marca de preprint. A busca por trabalhos próximos está registrada. | Nada |
| **3. Método e definições** | Reescrever os Capítulos 2 e 4: termos, métricas, reuso de dados, estatística. | Todo termo é definido antes do uso. Cada métrica e limiar tem justificativa. | Fase 0 (métrica) |
| **4. Resultados** | Reescrever o Capítulo 5 no sumário proposto e mover o resto para apêndice. Fazer os três gráficos. | Cada seção abre com a resposta. Exploratório e registrado estão separados. O exp39 aparece como rejeitado. | Fases 1 e 3 |
| **5. Plano** | Reescrever o Capítulo 6 com confirmação viável, riscos e datas. | Nenhum item já foi feito. O conjunto de confirmação existe e o poder foi calculado. | **Orientação**; fase 0 |
| **6. Introdução, relacionados e título** | Alinhar perguntas, contribuições e lacuna ao que o Capítulo 5 mostra. | Cada contribuição aponta para uma seção e um teste. | Fases 2, 4 e 5 |
| **7. Resumo e abstract** | Escrever por último, equivalentes. | No máximo 300 palavras e quatro números cada. | Fase 6 |
| **8. Auditoria final** | Conferir cada número contra o JSON, por alguém que não escreveu. Compilar no Overleaf. Leitura do autor. | Nenhuma divergência aberta. PDF sem avisos de referência. | **Autor** |

### Decisões da fase 0

| Decisão | Recomendação |
|---|---|
| Eixo | Nomes e iscas: o que o treino com evidência ensina. Compacidade como apoio. |
| Título | Tirar “Chain-Following” e “Skill”. Por exemplo: “What Training with Earlier Evidence Teaches a Small Multi-Hop Evidence Selector”. |
| Métrica principal | Conjunto exato e recall@5 lado a lado, com a história da escolha declarada. Na confirmação, uma só, fixada antes. |
| Confirmação | 2WikiMultiHopQA ou HotpotQA, com identificadores conferidos contra os usos anteriores. MuSiQue não tem dados limpos suficientes. |
| Conferência humana das iscas | Sim, uma amostra rotulada pelo autor antes da defesa. |
| Rodar mais antes do exame? | Não é necessário para a qualificação. Exp35 e outra dose do exp39 cabem no plano. O exp36 fica fora. |
| Idioma | Confirmar com a secretaria se o inglês é aceito. |

## Anexo: o que está errado ou velho nos rascunhos

| Gravidade | Arquivo | Problema |
|---|---|---|
| Médio | `esboco.md` (linhas 3, 19, 89, 98–117), `roteiro_slides.md` (slide 12), `resultados_apos_exp23.md:73`, `secoes_propostas.md:66-74` | Tratam o exp39 como em execução, com espaços vazios. Preencher com **rejeitado**: −1,4 [−3,1; +0,2] contra o controle; −0,7 [−2,4; 0,9] contra negativas aleatórias; perguntas sem isca, −1,3 [−2,8; 0,0]. |
| Médio | `resultados_apos_exp23.md:29` | “Rank 2 … loses more than 3 points to the full model in two of the five.” Isso só vale **pelo intervalo**. Na estimativa pontual são três modelos (−4,9, −5,5 e −6,6). O ledger registra que a afirmação geral “posto 2 perde mais de 3 pontos” foi contrariada. Reescrever com os dois critérios. |
| Médio | `perguntas_da_banca.md`, P2 | “Aproveita” a evidência é forte demais: parte do efeito é dano ao controle. Use o ganho sobre o controle sem evidência. Falta uma pergunta sobre o exp39. |
| Médio | `referencias_conferidas.md:28` | GBR com publicação “not checked”. Está aceito na AAAI 2027. |
| Menor | `referencias_conferidas.md:10` | EGR “not checked”. O DOI do SSRN consta no Crossref com esse título. |
| Menor | `secoes_propostas.md` | A definição de isca precisa ser a mesma do exp37 e da regra de treino do exp39. A frase de novidade é provisória e não pode entrar como está. |
| Menor | `revisao_do_texto.md` e `esboco.md` | Um diz que não há pergunta de treino sem pontuação; o outro fala em 431 reservadas. Só são compatíveis com a ressalva “não pontuadas pelos seletores desta linha”. |

No mais, a direção do `esboco.md` é boa e coincide em grande parte com o sumário proposto aqui.
