# 07 — GRITHopper e Beam Retrieval

## Resumo cruzado (as duas perguntas)

- **O ganho grande em EM no MuSiQue é do Beam Retrieval** (53,50 → 77,37 com beam 1, DeBERTa-large). **O GRITHopper não reporta EM nem conjunto exato**: a métrica dele é Hits@1 por salto.
- **O EM do Beam Retrieval foi medido com o número de saltos k conhecido** no código liberado (detalhe abaixo). O texto diz que a parada é por limiar τ = −1. Não é comparável a um seletor que decide k.
- **O ganho não é decomposto.** Beam 2 vale +1,3 (base) e +1,9 (large); duas cabeças, +1,1 contra uma e +2,0 contra quatro. Os +20 pontos restantes não têm ablação: condicionamento nas escolhas anteriores, ordem ouro por salto, treino sobre os próprios prefixos, encoder, esquema de treino e k conhecido mudam juntos.
- **Transfere para modelo pequeno:** a receita de treino e inferência do Beam Retriever (abaixo). Do GRITHopper transfere pouco: um sinal "pós-recuperação" (resposta final) como tarefa auxiliar, e filtrar negativos que contêm a sub-resposta.

---

# Ficha A — Beam Retrieval

## 1. Identificação
*End-to-End Beam Retrieval for Multi-Hop Question Answering*. Jiahao Zhang, Haiyang Zhang, Dongmei Zhang, Yong Liu, Shen Huang. NAACL 2024 (conferência principal). arXiv 2308.08973, v2 (1/4/2024). https://arxiv.org/abs/2308.08973 · código: https://github.com/canghongjian/beam_retriever

## 2. O que foi lido e como
HTML do arXiv v2 inteiro (texto e apêndices A–E); figuras não inspecionadas visualmente. Código: `retrieval/retriever_model.py`, `retrieval/datasets.py`, `train_beam_retriever.py`, `run_train_retr_musique.sh`, trechos de `test_model_tmp.py` e as predições `results/retrieval/musique_pred_best.json`. Nada foi executado nem reavaliado contra o ouro.

## 3. Método
- **Entrada:** salto 1: `[CLS] Q p_i [SEP]` para cada passagem; salto t: `[CLS] Q p̂_1 … p̂_{t-1} p_j [SEP]`, máx. 512 tokens, truncando por passagem.
- **Modelo:** DeBERTa-v3 base ou large (cross-encoder); cabeça linear de 2 classes para o salto 1 e outra, igual, para os saltos seguintes.
- **Treino (texto §3.4 + código):**
  - Perda por candidata: entropia cruzada de 2 classes (no código, `CrossEntropyLoss` média sobre as candidatas do salto), somada entre saltos. Não é softmax sobre o pool, apesar da eq. 1.
  - **Negativos: todas as demais candidatas** de cada salto e de cada feixe (a amostragem no código está marcada como obsoleta).
  - **Ordem ouro** no MuSiQue (`question_decomposition`): no salto 1 só o primeiro apoio é positivo; no salto t, positivo é o conjunto {prefixo + candidata} igual aos t primeiros apoios.
  - **Treino sobre as próprias escolhas** (não é *teacher forcing*): os prefixos são o top-B do modelo; se nenhum feixe está certo, a cadeia é interrompida (`use_early_stop`).
  - Embaralha a ordem entre o bloco anterior e a candidata.
- **Hiperparâmetros:** texto: 16 épocas, lr 2e-5, 1 pergunta por lote, RTX 4090. Script do MuSiQue: 20 épocas, lr 1e-5, base, beam 2. Há divergência.
- **Inferência:** beam B; o código ordena pela pontuação **do último passo** (não acumula entre saltos). Texto §3.3: para quando a melhor pontuação cai abaixo de τ = −1 (§4.2.1).
- **Custo:** Tabela 1 (base): memória 100/119/150/194% e velocidade 100/58/42/36% para B = 1–4. Inferência no HotpotQA: 125 ms (B=1), 196 ms (B=2) (Tabela 2). Segundo o GRITHopper (Tabela 11), treino em todos os datasets: base 112 h, large 289 h, uma GPU.

## 4. Resultados (MuSiQue-Ans, dev; 20 candidatas)
EM = conjunto de passagens idêntico ao ouro (Tabela 3, encoder large):

| Método | EM | F1 |
|---|---|---|
| SA Selector | 30,37 | 72,30 |
| Ex(SA) | 53,50 | 79,24 |
| Beam, B=1 | 77,37 | 89,77 |
| Beam, B=2 | 79,31 | 90,51 |

Base (Tabela 1): EM 74,18 / 75,47 / 74,56 / 74,43 para B = 1–4. Teste (Tabela 4): Sp F1 90,0 (B=1) e 91,4 (B=2); resposta F1 66,9 e 69,2.

**k conhecido.** No código liberado, `hops = hop if hop > 0 else len(sf_idx[0])`: a avaliação no treino usa o número de apoios ouro, e `test_model_tmp.py` passa `hop = int(id[0])`, lido do prefixo do id. Não há τ no `forward`. Nas 2.417 predições de dev liberadas, o tamanho previsto coincide com o prefixo do id em **todas** (1.252 com 2, 760 com 3, 405 com 4). Conclusão nossa: os números liberados usam k oracular.

Outros: IIRC (Ap. D): um passo 57,35 → B=1 85,01 → B=2 86,90 (EM). HotpotQA: EM 97,29 (B=1), 97,52 (B=2) contra 96,85 do melhor anterior.

## 5. Análise dos autores
- Ganho atribuído à modelagem de ponta a ponta do processo inteiro (§5) e, no beam, a mais sequências negativas, que ensinam a parar (Ap. C; Tabela 8: pontuação do salto extra cai de −2,65/−2,41/−2,83 para −2,85/−2,90/−3,32).
- B>2 piora levemente: atribuem ao desbalanceamento com mais negativos.
- Ablações (Tabela 6, base, EM; x,y = beam de treino, de inferência): 1,1 74,18 · 2,2 75,47 · 3,3 74,56 · 3,2 74,31 · 3,1 74,06 · 2,1 75,13 · 1,1 com 4 cabeças 72,16 · 1,1 com 1 cabeça 73,11. Não testaram inferência com beam maior que o de treino.
- Embaralhamento (Ap. E, Tabela 10): Sp sem embaralhar no recuperador 89,4. A linha de referência traz "66,9" em An e em Sp, provável erro de digitação (Tabela 4 dá 90,0).

## 6. Limitações e trabalhos futuros dos autores
Seção *Limitations*: (1) custo de treino cresce com o beam; (2) dificuldade de uso isolado em domínio aberto. Propõem reduzir o consumo de treino e permitir recuperação aberta com número variável de saltos. Conclusão: esperam soluções mais avançadas sobre essa base.

## 7. Crítica nossa
- k oracular no código contradiz a parada por τ descrita. O EM não vale como evidência de que o método sabe parar.
- Não há controle "um passo, mesmo DeBERTa, mesmo treino, mesmo k" no MuSiQue. O salto de 53,50 para 77,37 mistura arquitetura, dados de ordem, épocas e protocolo. Não verificamos se Ex(SA) usa k conhecido.
- Sem sementes nem intervalos; diferenças de 1 ponto nas ablações não são conclusivas.
- Checkpoint escolhido pelo EM de dev, o mesmo conjunto reportado.
- Comparação com o nosso: eles treinam no MuSiQue-Ans completo (cerca de 20 mil perguntas), com DeBERTa; nós, MiniLM-L6 em 1.000.

## 8. O que modificar no nosso cenário
Nossos "todos os negativos" já deram +5,4; o que segue supõe que o seletor iterativo ainda não faz cada item.

**A1. Treinar sobre os próprios prefixos, com ordem ouro e todos os negativos em cada passo.**
- Muda: prefixos do treino vêm do top-1/top-2 do modelo; sem prefixo certo, corta a cadeia.
- Por quê: é a receita do sistema com 74–79 de EM; ataca o desencontro treino/inferência, onde as iscas pegam. A contribuição isolada não foi medida no artigo.
- Ganho (palpite): +2 a +6 no conjunto exato.
- Custo (palpite): 1–2 h de T4 por semente (1.000 perguntas, cerca de 70 sequências por pergunta); 6–12 h para dois braços e três sementes.
- Já feito: Beam Retriever; a ideia geral é a de *learning to search* (DAgger), de memória nossa, não conferida.
- Teste que mata: nos erros atuais, medir quantos ocorrem no passo ≥2 **dado prefixo correto** contra quantos vêm do passo 1. Depois, uma semente com prefixo ouro contra prefixo previsto.

**A2. Beam 2–3 só na inferência, no checkpoint que já temos.**
- Muda: mantém B prefixos; comparar último passo (como no código) com soma dos passos.
- Por quê: B=2 deu +1,3 (base) e +1,9 (large), com treino no mesmo beam.
- Ganho (palpite): 0 a +2. O artigo não testa inferência com beam maior que o de treino.
- Custo: menos de 0,5 h.
- Já feito: Beam Retriever, BeamDR.
- Teste que mata: o oráculo do beam (o conjunto certo está entre os B finais?) em dev; se subir menos de 3 pontos, abandonar.

**A3. Cabeça separada para o salto 1.**
- Muda: duas cabeças lineares.
- Por quê: 74,18 contra 73,11 (uma) e 72,16 (quatro).
- Ganho (palpite): 0 a +1, abaixo do nosso ruído. Fazer só junto de A1.
- Custo: desprezível além do retreino.
- Teste que mata: três sementes, pareado; se o intervalo incluir zero, descartar.

---

# Ficha B — GRITHopper

## 1. Identificação
*GRITHopper: Decomposition-Free Multi-Hop Dense Retrieval*. Justus-Jonas Erker, Nils Reimers, Iryna Gurevych. EACL 2026 (principal). https://aclanthology.org/2026.eacl-long.5/ · arXiv 2503.07519 (v2, 22/1/2026).

## 2. O que foi lido e como
HTML do arXiv 2503.07519 inteiro, com apêndices A–I; figuras não inspecionadas visualmente. Os principais números foram conferidos por busca no texto extraído do PDF da ACL (presentes; sem leitura linha a linha do PDF). Código do GRITHopper não consultado.

## 3. Método
- **Entrada:** texto `pergunta + passagens já recuperadas` com instruções no estilo ReAct; o vetor resultante busca a próxima passagem (bi-encoder, como o MDR). Passagens são codificadas uma vez.
- **Modelo:** GRITLM (Mistral-7B).
- **Treino:** perda contrastiva + perda de linguagem causal nos mesmos tokens. Texto "pós-recuperação" só na parte generativa: a resposta final, e opcionalmente uma passagem ruim rotulada "Irrelevant". 10 negativos difíceis minerados por positivo, filtrando os que contêm a sub-resposta; o mais difícil vai para a perda generativa (Ap. B.1). Lote contrastivo 2048, generativo 256, 5 épocas (Ap. I).
- **Inferência:** um encode por salto e busca por similaridade; parar ou reordenar exige passes causais extras.
- **Custo:** 8×A100-80GB, 181 h, 1.448 GPU-h no treino em todos os datasets (Tabela 11). Fora do nosso orçamento.

## 4. Resultados
**Métrica:** Hits@k por salto, **condicional**: só avalia o salto seguinte se o anterior acertou (§3.3); a ordem é guiada pelo ouro. Não é EM.

Tabela 1 — MuSiQue *distractor* (treino só no MuSiQue nos GRITHopper), Hits@1 médio:

| Modelo | Hits@1 |
|---|---|
| GRITHopper, só contrastiva | 78,02 |
| + causal sem pós-recuperação | 80,78 |
| + resposta | 82,08 |
| + resposta e negativos | 82,32 |
| Beam Retriever base (só MuSiQue) | 80,98 |
| Beam Retriever base (todos) | 81,78 |
| Beam Retriever large (todos) | 85,10 |
| Reordenação causal do GRITHopper | 59,04 |

Parada ponta a ponta (número correto de saltos): GRITHopper 75,00; Beam Retriever 38,21. Ap. D: paradas cedo 347 contra 945; excessos 25 contra 0.

Tabela 3 — recuperação aberta, MuSiQue, Hits@1 por salto 1/2/3/4 (média): GRITHopper 94,25/76,13/55,45/32,10 (76,42); GRITLM 91,15/57,51/22,32/5,43 (60,51); Beam Retriever 88,75/60,70/30,73/12,84 (62,80). Fora da distribuição (MultiHop-RAG): 55,87 contra 40,19 e 22,22.

## 5. Análise dos autores
- A perda generativa no mesmo dado melhora a recuperação (RQ1: +2,8); a resposta final dá um alvo mais claro (+1,3).
- Negativos causais: +0,24 em *distractor*, mas mais queda ao passar para recuperação aberta (7,32 contra 5,09 no MuSiQue).
- Beam Retriever large/XL sobreajusta aos distratores (Ap. A.1, distractor/aberta): base 81,78/62,80; large 85,10/61,90; XL 72,36/58,24.
- Tabela 2 (todos os datasets, aberta, 2 sementes), MuSiQue: com resposta e negativos 76,16; só resposta 75,95; sem pós 75,22. Em ExFever e HoVer o pós-recuperação não ganha.
- Ap. B.1: mineração é essencial; reinicializar um modelo com negativos minerados por um checkpoint deu +4% no MuSiQue (preliminar, sem tabela). Currículo por época sobreajustou.

## 6. Limitações e trabalhos futuros dos autores
§8: escala para corpora muito grandes; dependência de bons negativos difíceis (e quedas no *reward learning* sem respostas e sub-perguntas); custo de treino (8×A100); desempenho não testado em cadeias ruidosas (ex.: QA conversacional); modelo só para esse fim; falta de baselines decoder comparáveis; parada e reordenação não otimizadas junto com a recuperação (melhor parada 75% contra 71,22% no checkpoint escolhido). Futuro (§8): ver se mais dados ou o alinhamento explícito dos objetivos gerativo e de recuperação fecham essa lacuna.

## 7. Crítica nossa
- Sem EM; Hits@1 condicional não se compara ao nosso conjunto exato.
- Diferenças da Tabela 1 pequenas (1,3 e 0,24) e sem intervalo; na Tabela 2, +0,7 no MuSiQue.
- O texto afirma superar o Beam Retriever no MuSiQue *distractor* (82,32 contra 81,78), mas a versão large dele faz 85,10.
- A parada do Beam Retriever foi implementada como "parar quando a pontuação cai", citando o Ap. C dele. O Ap. C e o §3.3 do artigo original falam em limiar τ. O 38,21 provavelmente subestima o Beam Retriever (e o código original recebe k pronto).
- Checkpoint escolhido pelo desempenho de recuperação em *distractor*.

## 8. O que modificar no nosso cenário

**B1. Tarefa auxiliar com a resposta, só no treino.**
- Muda: cabeça extra no cross-encoder que marca o *span* da resposta (ou da sub-resposta) nas entradas com apoio; descartada na inferência.
- Por quê: resposta como alvo extra deu +1,3 (Tabela 1) e +0,7 (Tabela 2), em 7B generativo. A transposição para cross-encoder é hipótese nossa.
- Ganho (palpite): 0 a +3.
- Custo (palpite): 4–8 h para dois braços e três sementes.
- Já feito: leitores multitarefa de SAE e R3 fazem resposta + apoio (citados no Beam Retriever, Ap. A), no leitor e não como ablação da seleção.
- Teste que mata: uma semente, mesmo orçamento de passos; se não passar de +1 em dev, parar.

**B2. Filtrar falsos negativos pela sub-resposta.**
- Muda: tirar da perda os não apoios que contêm a sub-resposta do salto.
- Por quê: o Ap. B.1 trata isso como parte da mineração; não há número isolado.
- Ganho (palpite): 0 a +1. Nosso resultado com iscas como negativos (−1,4) sugere que mexer nos negativos rende pouco.
- Custo: 1–3 h.
- Já feito: GRITHopper.
- Teste que mata (sem GPU): contar a fração de não apoios que contém a sub-resposta; abaixo de ~2%, abandonar.

**B3. Parada explícita, apenas se o nosso k for desconhecido.**
- Muda: opção "parar" pontuada junto das candidatas, ou limiar calibrado em dev.
- Por quê: parada é gargalo: 75% de acerto, e o erro dominante é parar cedo (347 contra 25).
- Ganho (palpite): depende do nosso erro de cardinalidade; não há número aplicável.
- Custo: 0–4 h (limiar: 0).
- Já feito: τ no Beam Retriever; ação "Irrelevant" no GRITHopper.
- Teste que mata: comparar o conjunto exato atual com o obtido dando k ouro; se a diferença for menor que 3 pontos, ignorar.
