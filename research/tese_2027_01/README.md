# Pesquisa da tese: proposta, grafo de decisão e próximos passos


## Resumo

**A pergunta que proponho agora:** quanto do ganho da seleção iterativa de evidências é só seguir nomes repetidos entre passagens, e um modelo nosso consegue um ganho que resista a iscas?

- **Achado que mudou o rumo:** quando o nome que liga os passos também aparece num texto errado (189 perguntas), o iterativo não ganha nada da passada única. Sem isca (372), ganha 19 pontos.
- **Uma passada mais ligações baratas** chega perto do iterativo: de 2,7 abaixo a 3,8 acima, conforme a checagem. Em 4 saltos ainda perde.
- **Próximo teste:** trocar nomes nos textos e pontuar de novo, com os modelos que já existem. Não treina nada.
- **Não rodar o exp36 como triagem:** ele gastaria o único conjunto que resta para confirmar.

Tudo aqui é exploratório, em perguntas já usadas. Nada foi registrado nem rodou em GPU.

**Atualização de 2027-01-01:** o [exp37](../../experiments/exp37_name_swap/README.md) foi registrado e rodou depois deste texto. O efeito de 5 pontos da isca injetada foi rejeitado (há um menor, de 2,4), e a marca da cadeia quebrada ficou indefinida. O restante desta página não foi revisto.
Depois dele rodou o [exp38](../../experiments/exp38_decoy_names/README.md): quando a isca e os apoios têm o mesmo nome, o iterativo perde 7,8 pontos \[5,8; 10,1\] em conjunto exato em relação a nomes diferentes; sem escolhas anteriores na consulta o efeito não aparece. Falta o controle que renomeia outro nome.

## O que mudou nesta rodada

| Antes | Agora | Por quê |
| --- | --- | --- |
| A árvore era o método | A árvore é só um controle | com notas reais ela perde do passo a passo por 2,9 pontos \[0,4; 5,4\], e três trabalhos não acham ganho em estrutura extra |
| Rodar o exp36 como triagem | Um teste registrado, uma vez | não existe pergunta de treino que nenhum modelo já tenha pontuado |
| Pergunta: o modelo de conjunto iguala o iterativo? | Pergunta: de onde vem o ganho do iterativo? | o resultado vale mesmo se o nosso modelo não ganhar |
| Novidade: uma passada com ligações | Novidade: a comparação controlada com o iterativo | a receita já existe (EGR, 2026) |
| 20 a 40 horas de GPU | o teste decisivo não treina | a conta antiga era para três métodos |

## Grafo de decisão

```mermaid
flowchart TD
    N1["N1: trocar nomes nos textos (exp37)<br/>modelos já treinados, sem treino novo"]
    N1 -->|"o nome da ponte derruba mais"| A["A: o ganho é seguir nomes"]
    N1 -->|"os dois derrubam igual"| B["B: há algo além de nomes"]
    A --> N2["N2: confirmação registrada<br/>8.963 perguntas, 5 sementes"]
    B --> N2
    N2 -->|"a ponte ganha nas perguntas com isca"| C["C: diagnóstico mais método"]
    N2 -->|"a ponte não ganha"| D["D: só diagnóstico"]
```

N1: trocar nomes nos textos · modelos já treinados, sem treino novo · nome da ponte contra nome de controle\
o nome da ponte derruba mais · A: o ganho é seguir nomes · vira o diagnóstico da tese\
os dois derrubam igual · B: há algo além de nomes · procurar o quê, por número de saltos\
N2: confirmação registrada · 8.963 perguntas, 5 sementes · uma passada, iterativo e a ponte\
a ponte ganha nas perguntas com isca · C: diagnóstico mais método · modelo nosso comparado com estatística\
a ponte não ganha · D: só diagnóstico · o que a seleção iterativa aprende de fato

## Hipóteses e o que derruba cada uma

| Hipótese | Cai se | Estado hoje |
| --- | --- | --- |
| H1: o ganho do iterativo é menor nas perguntas com isca | os dois ganhos diferirem menos de 5 pontos | 23 pontos de diferença, exploratório |
| H2: uma passada mais ligações não perde para o iterativo por mais de 3 pontos | o limite inferior ficar abaixo de −3, com o combinador ajustado só em treino | −0,9 no melhor caso, −8,3 no pior |
| H3: escrever o nome da ponte num texto errado derruba o iterativo mais que um nome de controle | a diferença for menor que 5 pontos | **caiu:** 2,4 pontos \[1,7; 3,1\] ([exp37](../../experiments/exp37_name_swap/README.md), 2027-01-01) |
| H4: nosso termo de ligação, treinado contra o atalho, ganha 4 pontos nas com isca | não ganhar, ou perder mais de 3 sem isca | não testado |
| H5: em 4 saltos o iterativo usa algo além de nomes | não ganhar de uma passada mais ligações por 5 pontos | ganha por 9, em 117 perguntas |

As margens são uma proposta para registrar antes de rodar. Para H3, um efeito real de 6 pontos seria visto cerca de 80% das vezes, e um de 5 só metade (estimativa). O poder de H4 ainda não foi calculado.

## Como mostrar que não é só atalho

As ideias são as de Clark e outros (arXiv 1909.03683) e do DRiFt (arXiv 1908.10763), que eu suponho serem o “Clark” e o “Draft” que você citou: treinar um modelo só com o atalho e cobrar do modelo principal o que o atalho não explica. O que se exige hoje, além disso, é um teste de intervenção que possa nos derrubar.

**1. Modelos só com o atalho, declarados antes**

| Modelo | O que vê | Conjunto exato hoje |
| --- | --- | --- |
| Posição ou tamanho | índice e número de palavras | 0,3 a 0,4 |
| Palavras em comum com a pergunta | BM25, título, nomes | 8,0 |
| Ligações sem rede entre passagens | título citado, nomes, palavras em comum | 31,5 a 32,1 |
| Regra publicada (EGR) sobre nossas notas | nota mais título, pesos fixos | 43,9 |
| Uma passada mais ligações com pesos aprendidos | o anterior mais a nota da rede | 58,0 |

**2. Testes que não treinam nada**

| Teste | O que se faz | Se o modelo raciocina | Se só casa nomes |
| --- | --- | --- | --- |
| Isca injetada | escrever o nome da ponte num texto errado; controle com outro nome | cai igual nos dois | cai só com a ponte |
| Renomear em todos os textos | mesmo nome novo em toda parte | não muda | não muda (mede o ruído da troca) |
| Quebrar a cadeia | trocar o nome só no texto do passo seguinte | ainda acha pela relação | volta ao nível de uma passada |
| Tirar uma evidência | contexto incompleto | a confiança cai | a confiança não cai |

**3. Treino contra o atalho** (o modelo de ligações, congelado, entra só no treino):

```latex
\text{treino: } \log \hat P(S) \propto s_\theta(S) + b_{\text{lig}}(S), \qquad \text{teste: } s_\theta(S)
```

**4. A ponte, como no ResNet.** A nota da passada única fica, e o termo de ligação entra por uma porta que começa em zero:

```latex
\text{nota}(j \mid S) = u_j + \gamma \cdot \operatorname{agg}_{i \in S}\, g_\theta(i, j), \qquad \gamma_0 = 0
```

Com γ igual a zero o modelo é exatamente o base, então a comparação fica limpa. Isso não garante que o termo novo aprenda uma relação: ele pode aprender só nomes, e por isso os itens 2 e 3. Os pesos de g começam aleatórios, porque com os dois em zero nada se move.

**O que o exp27 ensina.** Ele já era uma ponte. Sem a penalidade chegou a 54,1, perto da concatenação (58,1). Com a penalidade caiu 12 pontos, e o alvo dela (resistir a um passo errado) não pode melhorar o conjunto exato. Não sabemos por que a penalidade encolheu tudo.

Os resultados de posto baixo (exp31 e exp32) também não separam “usa a evidência” de “usa nomes”. O corte com isca pode ser aplicado às escolhas já salvas, sem GPU.

## Resultados com notas de um modelo real

701 perguntas de desenvolvimento do MuSiQue, notas do seletor de uma passada e escolhas do iterativo já salvas no repositório. Conjunto exato, em %, com o número de evidências dado.

| Modelo | Total | 2 saltos | 3 saltos | 4 saltos |
| --- | --- | --- | --- | --- |
| Uma passada | 43,1 | 53,8 | 39,1 | 17,1 |
| Iterativo | 54,2 | 64,0 | 46,4 | 38,5 |
| Passada mais soma de pares | 48,1 | 58,1 | 44,5 | 23,9 |
| Passada mais ligação livre | 54,5 | 68,7 | 47,6 | 23,6 |
| Passada mais árvore | 55,2 | 68,0 | 49,7 | 25,4 |
| **Passada mais passo a passo** | **58,0** | **69,8** | **53,6** | **29,6** |

**Tentativas de derrubar o resultado** (passo a passo menos iterativo):

| Checagem | Diferença \[intervalo de 95%\] |
| --- | --- |
| Validação cruzada, 701 perguntas | +3,8 \[−0,9; 8,3\] |
| Ajusta numa metade, mede na outra, nos dois sentidos | +2,7 \[−3,1; 8,6\] e +2,8 \[−2,7; 8,3\] |
| Com a nota dos 20 candidatos, 290 perguntas | −1,7 \[−7,4; 3,9\] |
| Sem nenhum sinal de título, nos dois sentidos | −2,7 \[−8,3; 3,2\] e +1,7 \[−4,0; 7,2\] |
| Regra simples (nota mais bônus de título) | −7,3 e −11,4 |

**Com e sem isca:**

| Perguntas | Uma passada | Iterativo | Passada mais ligações | Iterativo menos passada |
| --- | --- | --- | --- | --- |
| Com isca (189) | 31,7 | 28,0 | 37,6 | −3,7 \[−10,5; 3,2\] |
| Sem isca (372) | 56,7 | 76,1 | 78,6 | +19,4 \[12,8; 25,9\] |

Explicação rival: as perguntas com isca são mais difíceis para todos. Por isso H3 mexe nos textos em vez de só separar as perguntas.

**Iterar só quando há dúvida** rende pouco: com metade das perguntas iteradas fica 2,9 pontos abaixo do iterativo e economiza 8% das passadas.

**Só com sinais de palavras, sem rede**, a árvore deu 75,6, 94,5 e 28,6 (HotpotQA, 2Wiki, MuSiQue), contra 69,1, 92,7 e 32,1 do passo a passo com os mesmos potenciais.

## Mapa dos trabalhos

A maioria foi lida por uma ferramenta que resume o texto: conferir cada número no PDF antes de citar. O mapa completo, com um bloco por trabalho, está no arquivo mapa\_trabalhos.md.

| Trabalho | O que já testou | O que admite ou deixou sem testar | Usamos |
| --- | --- | --- | --- |
| EGR (SSRN 7703822) | nota mais título, sem treino: MuSiQue 19,3 para 27,0 em 3 passagens | só Wikipédia com títulos; sem iterativo, sem conjunto exato | linha de base obrigatória |
| TitleBridge (arXiv 2612.45681) | ligação por título: ganho só em 2 saltos | declara que não compara com cross-encoder | citar |
| Title Anchors (arXiv 2612.36692) | título soma 1,7 no MuSiQue; piora em notícias | depende de títulos que são nomes | copiar a ablação |
| Beam Retrieval (arXiv 2308.08973) | iterativo: 79,3 de EM no MuSiQue; feixe 3 piora | sem resultado por salto; sem a mesma rede sem iterar | versão pequena como iterativo |
| Path Retriever (arXiv 1911.10470) | codifica uma vez, escolhe por passos; sem o passo, F1 cai de 72,4 para 52,5 | depende de hyperlinks | antepassado a citar |
| S²LMR (arXiv 2611.28995) | passada única: 0,67 contra 0,69 do iterativo; sem ordem 0,69 | sem resultado por salto; sem ligações | vizinho mais próximo |
| SAE (arXiv 1911.00484) | atenção entre documentos: 70,7 para 87,1 no HotpotQA | nada além de 2 saltos; fraco em ponte | linha de base obrigatória |
| FE2H (arXiv 2205.11729) | segunda passada vale 6,4 pontos no HotpotQA | não testa MuSiQue nem ligações | citar contra nós |
| HUG (arXiv 2305.14237) | probabilidade global de conjuntos de documentos | sem rótulo de evidência, sem ordem | citar |
| Contextual Plackett-Luce (arXiv 2605.09112) | nota individual mais pares, passo a passo | fora de texto | origem da forma |
| SetCE (arXiv 2607.05712) | nota do conjunto inteiro, uma passada | sem termo de ligação, sem conjunto exato | opcional |
| VERNIER (arXiv 2611.40954) e QUBO (arXiv 2607.12334) | termo de pares por semelhança não ajudou | nosso termo é de ligação, com direção | alerta |
| DPP (arXiv 1905.12962) | determinante para conjuntos | o simétrico só afasta parecidos | controle da árvore |
| Árvores latentes (arXiv 1906.01472) | em 4 de 5 bases, ganho pequeno ou negativo | tarefas de uma frase | razão para rebaixar a árvore |
| Qiu e outros (arXiv 2610.40409) | treinar nos próprios erros: 44,6 para 50,5 | uma semente | plano se o erro em cadeia dominar |
| Yoon e outros (arXiv 2612.06892) | dar a ponte: 54,2 para 74,6; nome de controle: 51,3 | sem modelo ajustado na tarefa | o desenho de controle a copiar |
| Min e outros 2019; DiRe (arXiv 2005.00789) | um texto sozinho resolve muito do HotpotQA | MuSiQue foi feito contra isso, mas nada impede repetir o nome | razão para o teste de isca |

### Escolhas do desenho e o apoio de cada uma

| Escolha | Apoio na literatura |
| --- | --- |
| MuSiQue como base principal | sim: no HotpotQA quase não é preciso juntar passos |
| Ligações por título | sim, só em texto com títulos de entidades |
| Negativas do mesmo contexto | sim (S²LMR, Path Retriever) |
| Treinar sem ordem | dividido: precisa de ablação nossa |
| Árvore e normalização sobre conjuntos | não: ficam como controles |
| Número de evidências dado | não: relatar também sem ele |
| Modelos pequenos | a razão é de método (muitos braços com o mesmo codificador), não só GPU; nenhum trabalho achado mede o ganho da iteração por tamanho |

### O trabalho mais parecido (EGR), visto de perto

O SSRN bloqueou meu navegador, então li o repositório do próprio autor (metodologia e artigo de divulgação), não o PDF.

| Ponto | O que há |
| --- | --- |
| Método | escolhe uma passagem por vez: 0,4 × relevância (mín-máx na pergunta) + 0,5 × título citado por uma já escolhida + 0,2 × título na pergunta |
| Treino | nenhum; MiniLM genérico; pesos fixos, vindos de desenvolvimento anterior |
| Compara com | o mesmo modelo sem ligações e uma busca densa |
| Métrica | todas as evidências em 3 passagens |
| MuSiQue | 19,33 para 27,00 em 300 perguntas, sem resultado por saltos |
| Outras bases | HotpotQA +19,7, 2Wiki +25,7, HoVer +15,7; zero em MultiHop-RAG e QASC |
| Limites que declara | depende de títulos citados; Wikipédia pode exagerar o ganho; sem garantia teórica; não mede respostas; conjuntos de candidatos diferentes entre bases |

**Derruba a nossa pergunta?** Não, mas tira uma novidade: não podemos dizer que “uma passada com ligações ajuda” é nosso. No repositório não há seletor iterativo, modelo ajustado, conjunto exato, resultado por saltos nem troca de nomes. Aplicada às nossas notas, essa regra dá 43,9, contra 43,1 da passada única e 54,2 do iterativo.

**Não li:** o PDF do EGR (pode trazer algo além do repositório), MAG (arXiv 2612.37124), HighwayRAG além do resumo. A busca não é exaustiva.

## Explicações rivais

| Outra explicação possível | Controle | Temos? |
| --- | --- | --- |
| Atalho de título ou de palavras | modelos só com atalho; isca injetada | em parte |
| Mais parâmetros | porta em zero; ligações embaralhadas entre textos | não |
| Ajuste desigual entre braços | mesma busca de taxa e mesmo número de execuções | não |
| Conjunto contra passo misturado com árvore contra livre | cruzar as duas escolhas com os mesmos potenciais | em parte |
| A amostra de treino (sempre as mesmas 1.000) | sortear outras amostras, não só sementes | não |
| Número de evidências dado | relatar com ele previsto e com F1 | não |
| Iterativo fraco | mesma busca de taxa, mais dados, feixe | não |
| Combinador ajustado em perguntas que o iterativo não viu | ajustar só em treino | não |
| Métrica e cortes escolhidos depois de ver | registrar antes; conjunto aberto uma vez | previsto |

## Banca: as perguntas difíceis

| Pergunta | Resposta honesta hoje | O que a tornaria forte |
| --- | --- | --- |
| Por que este método e não outro? | não há prova de que a árvore seja a forma certa; a escolha se defende como família aninhada, que permite atribuir diferenças | os quatro braços com o mesmo codificador, por salto |
| Como sabe que apoia a sua hipótese e não outra? | não sabemos: os dados hoje favorecem “segue nomes” | isca injetada e cadeia quebrada, com o controle de renomear |
| O ganho não é só mais parâmetros e treino? | não controlado | porta em zero e ligações embaralhadas |
| Seu iterativo é forte? O Beam publica 79 | não: o nosso faz 54 com 1.000 perguntas de treino | mesma busca de taxa, mais dados, feixe; ou dizer que vale para modelo pequeno |
| O combinador viu perguntas que o iterativo não viu | pode explicar parte do ganho | ajustar só em treino |
| Não é acaso ou escolha depois de ver? | os cortes foram escolhidos olhando os dados | registrar e abrir o conjunto uma vez |
| Por que não um modelo grande, com mais tempo de GPU? | a pergunta é de onde vem o ganho, e isso pede muitos braços iguais | um braço grande só no teste de isca |
| A ponte garante que aprende a relação? | não; garante só que o base está dentro | treino contra o atalho e porta relatada por corte |
| A matemática da árvore é de 2007; o que é seu? | a árvore não é a contribuição | a decomposição do ganho e os testes de intervenção |
| E com 100 candidatos? | a conta exata não cabe | declarar o limite ou podar antes e medir a perda |

## Como separar diferença real de acaso

1. **Mesma pergunta** para os dois modelos, olhando onde diferem.
2. **Grupos** de perguntas que compartilham passos, em vez de perguntas soltas.
3. **Troca de sinal:** se não houvesse diferença, trocar o sinal da diferença de um grupo não mudaria nada. Se o valor observado quase nunca aparece nas trocas, dificilmente é sorte.
4. **Intervalo** por sorteio de grupos com repetição.
5. **Várias sementes**, e o intervalo decidido contando a variação entre elas.
6. **Marcas antes de ver** os números.

**Poder.** Toda pergunta de treino já foi pontuada por algum modelo. A confirmação usaria 6.546 de treino mais 2.417 de desenvolvimento (8.963, em 1.463 grupos), com 5 sementes. Pelos cálculos da revisão, um ganho real de 2 pontos seria visto 86% das vezes. Para “não perder por 3” o poder fica entre 65% e 76%, conforme o nível do teste: abaixo dos 80% usuais, e é preciso escolher isso antes.

## Amanhã no computador

1. **Guardar o trabalho:** o envio para o GitHub daqui foi recusado (a conta conectada não tem permissão de escrita). Na pasta para\_o\_repositorio do projeto, aplicar o patch com `git am tese_2027_01.patch` e dar `git push`.
2. **PDF do EGR** (SSRN 7703822): se puder baixar, anexe no chat e eu confiro o que falta.
3. **Revisão e registro do exp37:** revisão adversarial do Codex em `experiments/reviews/`, depois o commit.
4. **Teste curto do exp37:** numa cópia, `SMOKE = True` e outro id de kernel, e `kaggle kernels push -p .` (cerca de 5 min).
5. **exp37 completo:** em `experiments/exp37_name_swap/`, `kaggle kernels push -p .` (45 a 75 min numa T4, estimativa). Depois, `python exp37_kaggle.py --analyze <pasta baixada>`.
6. **exp35** já está registrado e é independente deste estudo: 4 a 6 horas de cota, depois da renovação, com `kaggle kernels push -p experiments/exp35_fair_tuning/kernels/main`.
7. **Não rodar o exp36** como está.
8. **Sem GPU:** aplicar o corte com isca às escolhas salvas dos exp26, exp27, exp31 e exp32.
