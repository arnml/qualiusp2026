# Ficha 04: Evidence Graph Reranking (EGR)

> **Aviso: o texto do artigo NÃO foi lido.** O SSRN respondeu 403 com verificação anti-robô (Cloudflare), que não foi contornada. Esta ficha descreve o **repositório do autor**, não o manuscrito. Alguém precisa abrir o PDF num navegador comum antes de citar o artigo.

## 1. Identificação
- **Título:** Evidence Graph Reranking: Training-Free Sequential Selection for Multi-Hop Evidence Retrieval.
- **Autor:** Angshul Majumdar (IIT Delhi, segundo o resumo da busca).
- **Ano e venue:** preprint SSRN 7703822. A busca mostra "Date Written" 30/09/2026 e "Posted" 18/11/2026 (não conferido na página). Não achei versão revisada por pares.
- **Links:** https://papers.ssrn.com/sol3/papers.cfm?abstract_id=7703822 ; https://github.com/AngshulMajumdar/Evidence-Graph-Reranker (commit `9c78472`, 30/10/2026, MIT).

## 2. O que foi lido e como
- **Lido** (git clone): README, MODEL_CARD, RELEASE_GUIDE, `core.py`, `neural.py`, `cli.py`, `app.py`, os dois scripts de `benchmarks/`, testes, `results/methodology.md`, `docs/article.md` (texto de divulgação), JSONs do MuSiQue e do MultiHop-RAG, linhas do MuSiQue no CSV, trechos do JSON dos seis conjuntos.
- **Por busca na web** (resumo de terceiros): identificação e a descrição curta do método.
- **Não lido:** o PDF (introdução, trabalhos relacionados, ablações, discussão, limitações, trabalhos futuros, apêndices), as figuras de `docs/images`.
- Nada foi executado.

## 3. Método (do código)
- **Entrada:** pergunta, pool de passagens (título e texto) e uma nota neural por passagem.
- **Modelo:** nenhum treinado. Nota = `cross-encoder/ms-marco-MiniLM-L6-v2` pronto (256 tokens, entrada "título. texto") ou cosseno do `all-MiniLM-L6-v2` (128 tokens).
- **Treino:** não há. Sem positivos, negativos ou perda.
- **Inferência:** escolha gulosa de k passagens:
  `0,4·relevância (min-max por pergunta) + 0,5·max link(já escolhida → candidata) + 0,2·casamento título–pergunta`.
  - `link(i,j)=1` se o título normalizado de j (≥ 4 caracteres) aparece no corpo de i.
  - Casamento = 1 se o título inteiro está na pergunta; senão 0,5 × fração das palavras do título presentes nela.
  - Empate: menor índice. Não há critério de parada: k é fixo.
- A nota neural **não relê** a pergunta com as escolhidas; só o termo de link muda entre os passos.
- **Custo:** grafo 0,66 ms/pergunta no MuSiQue; cross-encoder 538,67 ms/pergunta (CPU).

## 4. Contribuição e resultados
Métrica: **cobertura completa** (todos os apoios anotados estão entre as k escolhidas), k fixo, não é conjunto exato.

k = 3, MS MARCO contra MS MARCO + grafo (`results/methodology.md`, `six_dataset_results.csv`):

| Conjunto | n | sem grafo | com grafo | ganho (pp) |
|---|---:|---:|---:|---:|
| HotpotQA | 600 | 60,83 | 80,50 | +19,67 [16,17; 23,33] |
| 2WikiMultiHopQA | 600 | 44,50 | 70,17 | +25,67 [22,17; 29,33] |
| HoVer (subconjunto casado) | 300 | 57,00 | 72,67 | +15,67 |
| **MuSiQue** | 300 | 19,33 | 27,00 | **+7,67** |
| MultiHop-RAG | 300 | 13,67 | 13,67 | 0,00 [−1,33; 1,33] |
| QASC | 300 | 13,00 | 13,00 | 0,00 |

MuSiQue (pool nativo de ~20, todos os apoios presentes):

| k | cosseno | MS MARCO | cosseno+grafo | MS MARCO+grafo |
|---:|---:|---:|---:|---:|
| 2 | 9,67 | 11,33 | 16,33 | 17,67 |
| 3 | 16,00 | 19,33 | 25,00 | 27,00 |
| 5 | 31,00 | 30,67 | 43,67 | 42,33 |
| 8 | 44,00 | 44,33 | 58,67 | 57,67 |

## 5. Análise do autor (só do repositório)
- Atribui o ganho às referências explícitas entre títulos, que ajudam a completar a cadeia.
- Atribui os empates à falta delas: no MultiHop-RAG há link em ~4%; no QASC não há títulos e a regra vira a ordenação neural.
- **Ablações:** o repositório não traz nenhuma por termo (0,4 / 0,5 / 0,2). Não se sabe quanto vale o link isolado do casamento com a pergunta. Se o PDF tem ablação, não sei.

## 6. Limitações admitidas e trabalhos futuros
Do repositório (MODEL_CARD "Known limitations"; methodology "Interpretation and limitations"):
- só liga o que está explícito em título e corpo; pode superestimar a transferência fora de corpora tipo Wikipedia;
- pools com o ouro garantido em parte dos conjuntos; não recupera apoio ausente;
- não mede a resposta de um LLM; não há garantia submodular;
- protocolos diferentes, percentagens não agregáveis; tempos não normalizados;
- os coeficientes "vieram de desenvolvimento metodológico anterior" e não foram reajustados nas amostras separadas.

**Trabalhos futuros:** não há no repositório (apenas a nota de que arestas semânticas ficaram de fora). Os do artigo não foram lidos.

## 7. Crítica nossa
- **Linha de base fraca:** cross-encoder MS MARCO sem ajuste no domínio. 19,33 no MuSiQue deixa muito espaço. Não há comparação com cross-encoder treinado, seletor iterativo, beam ou outro método de grafo no repositório. O +7,67 não diz quanto sobra sobre um modelo treinado como o nosso.
- **k fixo:** com perguntas de 2 a 4 saltos, @2 é impossível para as de 3 e 4, e @3 para as de 4. O número não é comparável ao nosso conjunto exato com 2 a 4 escolhas.
- **Origem dos coeficientes:** não documentada; não dá para excluir ajuste em dados dos mesmos benchmarks.
- **Reprodução parcial:** `methodology.md` cita uma pasta `reproduce/` que **não está no repositório**. Só HotpotQA e 2Wiki têm resultados por pergunta; faltam notas e pools, e o MuSiQue só tem agregados (sem IC no JSON lido, sem quebra por saltos).
- HoVer é um subconjunto (300 de 908 casáveis).
- **Iscas:** o link vai do corpo da escolhida para o título da candidata. Passagens com o mesmo título ganham o mesmo bônus, certas ou erradas, e uma primeira escolha errada propaga o bônus. Não há análise disso.
- **Evidência nossa em contrário:** exp05 e exp08 já viram que link de título não separa acertos de falhas quando o modelo é treinado (exp05: o ouro achado menciona o título do perdido em 35–37% dos acertos e 33–39% das falhas).

## 8. O que modificar para aumentar o ganho no nosso cenário

### P1. Somar o link dirigido às notas do nosso seletor iterativo
- **Muda:** nota = logit + λ·link(escolhidas → candidata) + μ·casamento; λ e μ ajustados em desenvolvimento (ou regressão logística).
- **Por que ganharia:** no artigo vale +7,67 no MuSiQue @3, mas sobre base sem treino.
- **Ganho esperado (palpite):** 0 a +2 pp de conjunto exato; provavelmente perto de 0, pelo exp05 e exp08.
- **Custo:** ~0 h de T4 se houver notas salvas por passo (CPU).
- **Já feito:** o próprio EGR; links de Wikipedia em PathRetriever (Asai et al., 2020; de memória, não conferido agora).
- **Experimento que mata:** aplicar sobre notas salvas em desenvolvimento, com controle de links embaralhados. Ganho < 1 pp ou igual ao controle encerra.

### P2. Beam pequeno sobre o seletor iterativo, com o link só como desempate de candidatos
- **Muda:** manter 2 a 4 cadeias parciais em vez da escolha gulosa; opcionalmente garantir no beam a candidata ligada por título.
- **Por que ganharia:** uma primeira escolha errada já perde o conjunto exato na escolha gulosa (observação registrada em H28). Não é ideia do artigo, que também é guloso.
- **Ganho esperado (palpite):** +1 a +4 pp.
- **Custo:** inferência apenas, menos de 2 h de T4.
- **Já feito:** MDR e Beam Retrieval (já no nosso posicionamento de literatura ou conhecidos; não conferidos agora).
- **Experimento que mata:** medir com oráculo, em desenvolvimento, quantas falhas têm o conjunto certo dentro do beam de largura 4. Se < 5 pp das perguntas, parar.

**Não proponho** adotar a regra 0,4/0,5/0,2 como método principal: nada no material lido indica ganho forte sobre um seletor treinado.
