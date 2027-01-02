# Busca: trabalhos de 2025-2026 ainda fora do mapa e da lista de leitura

Feita em 2027-01-02. É busca, não ficha. Excluídos os que já estão em `mapa_trabalhos.md` ou `reading_list.md` (inclusive MECS, MAG, MAGNET, SetCE, SetR, DPS, OptiSet, QRRanker, GRITHopper, Recursive Dense Retrieval, CED-RAG, SCES-RAG, Qiu et al., S²LMR).

## 0. Conclusão

- **Não achei método novo que mostre ganho forte em seleção fechada de ~20 passagens do MuSiQue, com codificador pequeno e conjunto exato.** Busca não exaustiva: "não achei" não é "não existe".
- Os ganhos grandes publicados vêm de (a) reordenador sem ajuste → ajustado ou com atributos de grafo, (b) recuperação aberta com LLM no laço, ou (c) modelos de 4-8B.
- Também não achei destilação de LLM para cross-encoder pequeno em seleção de conjunto multi-salto, nem aumento contrafactual para esse seletor.
- **Não citar três trabalhos retirados pelos autores** (seção 1).

## 1. Retirados (página do resumo lida no arXiv)

| Trabalho | Por que aparece na busca | Motivo declarado |
|---|---|---|
| DualView, [arXiv 2605.18767](https://arxiv.org/abs/2605.18767) (retirado em 21/10/2026) | anuncia 97,8 de cobertura completa em 4 passagens no MuSiQue com 11M de parâmetros | "critical dataset error": o MuSiQue usado era uma variante com negativos de HotpotQA e MultiWiki; comparações inválidas |
| RCER, [arXiv 2610.19398](https://arxiv.org/abs/2610.19398) (28/11/2026) | seleção conjunta no MuSiQue | revisão do manuscrito |
| SG²RAG (ganho semântico), [arXiv 2610.15285](https://arxiv.org/abs/2610.15285) (17/11/2026) | complementaridade entre documentos | "inaccuracies" |

Os resumos de busca repetem os números do DualView sem avisar da retirada.

## 2. Achados

"Extrator" = texto passou por ferramenta que resume (não é leitura linha a linha; conferir números no PDF). "Direta" = li o texto da página nas partes indicadas. "Resumo" = só resumo ou trecho de busca.

### 2.1 Seleção em pool fechado (o mais próximo de nós)

**A. SPARE-RAG**: Evidence Repair and Verification-Guided Sequential Neural Pruning. 2026, Information (MDPI) 17(10):1052. [link](https://www.mdpi.com/2078-2489/17/10/1052)
- Método: pool fechado (~20 no MuSiQue); um LLM 7B lista necessidades e acrescenta passagens que as cobrem; um DeBERTa-v3-base condicionado no conjunto propõe retiradas, outro verifica cada uma.
- Números (MuSiQue, 1.000 perguntas): cadeia completa 50,3 × 46,1 (BGE-v2-m3 com o mesmo número de passagens, 4,38) × 49,4 (LLM 7B direto) × 43,2 (BGE top-4). F1 de evidência 57,83 × 56,29.
- **O ganho vem do reparo com LLM, não do seletor treinado:** só reparo 50,3; completo 50,3; sem reparo 43,2.
- Lido: direta até 45 mil caracteres (método e protocolo), trechos de resultados e todas as tabelas.

**B. PAGE-RAG**: Path-Aware Graph-Enhanced Context Selection. 2026, preprint v2. [arXiv 2608.29753](https://arxiv.org/abs/2608.29753)
- Método: grafo local (vizinhança no documento e entidade comum), caminhos pontuados e depois unidades; dois ranqueadores de 10,9 mil parâmetros sobre a nota de um reordenador congelado; treino em 3.000 perguntas.
- Números (MuSiQue, top-20 → 5, F1 de apoio): BGE-large 52,68 → 62,74; BGE-v2.5 57,65 → 63,84; **sobre o BGE-v2.5 já ajustado, 64,39 → 65,64** (teto com 5 unidades: 68,08). Só ajustar o BGE-large dá 52,68 → 62,52.
- Ablação: sem alinhamento com a pergunta 50,64; sem grafo 54,09 (completo 62,74).
- Lido: extrator, 100 mil de 159 mil caracteres.

**C. GNN-Ret / RGNN-Ret**: Graph Neural Network Enhanced Retrieval. NAACL 2025. [PDF](https://aclanthology.org/2025.naacl-long.337.pdf)
- Método: grafo de passagens (estrutura e palavras-chave) + GNN sobre a semelhança; a versão recorrente usa os grafos dos passos anteriores, com LLM decompondo.
- Números (MuSiQue, acerto de resposta julgado por ChatGPT, não de seleção): SBERT 23,8 → 27,3. **Rótulo do passo** na versão recorrente: todos os apoios em todo passo 27,1; só o do passo 30,2; o do passo e os seguintes 31,3.
- Lido: texto do PDF extraído, só Tabelas 2 a 4 e trechos em volta.

**D. RSRank**: Relevance from Representational Shifts. 2026, preprint em revisão. [arXiv 2606.17468](https://arxiv.org/abs/2606.17468)
- Método: projeções treinadas sobre o deslocamento do estado da pergunta ao condicionar no documento, alinhado ao do conjunto-ouro; base Qwen3-Reranker-8B.
- Números (MuSiQue): NDCG@5 78,8 → 84,0; Recall@5 84,0 → 88,8 (contra o próprio Qwen3-Reranker-8B).
- Limitação declarada: negativos aleatórios em parte da avaliação. Nota independente por documento.
- Lido: direta, trechos do HTML (dados, Tabelas 2-3, limitações).

**E. Gumbel Reranking**. ACL 2025. [ACL](https://aclanthology.org/2025.acl-long.354/) / [arXiv 2502.11116](https://arxiv.org/abs/2502.11116)
- Método: perda de conjunto sem rótulo: máscara top-k relaxada no leitor congelado, o reordenador aprende pela perda de geração.
- Números (MuSiQue, FiD-Large, 20 candidatos): Recall@5 57,9 (RankT5) contra 55,0 do melhor rival; EM de resposta no máximo +0,4. **Atenção:** o extrator pode ter trocado o bloco de dados da tabela (EM ~40 é alto para MuSiQue); conferir.
- Lido: extrator, quase inteiro.

**F. CoRe-R**: Contrastive Retrieval Heads. 2025, preprint. [arXiv 2510.02219](https://arxiv.org/abs/2510.02219)
- Método: escolhe <1% das cabeças de atenção de um LLM por contraste com negativos difíceis; sem treino de pesos.
- Número (MuSiQue, top-40): R@5 60,8 × 59,2 (QR-R, Qwen3-4B).
- Lido: extrator, 100 mil de 121 mil.

**G. Shapley Context Pruning**. 2026, preprint. [arXiv 2607.16209](https://arxiv.org/abs/2607.16209)
- Método: função de valor de conjunto (Deep Sets, 3M) sobre embeddings de sentenças, perda de margem; valor de Shapley por amostragem.
- Número: relata a maior AUC por pares no MuSiQue; o número exato não veio no texto lido.
- Lido: extrator, parcial. Relevante como função de conjunto pequena e treinável.

**H. Cascatas de reordenadores com crédito de Shapley**. 2026, preprint. [arXiv 2611.33844](https://arxiv.org/abs/2611.33844)
- Método: MiniLM congelado + cabeça treinada só em MS MARCO.
- Número: **negativo** no MuSiQue (NPRS 0,729 contra 0,748 do cosseno congelado).
- Lido: extrator, parcial.

### 2.2 RL

**I. BAR-RAG**: Boundary-Aware Evidence Selection. 2026, preprint. [arXiv 2602.03689](https://arxiv.org/abs/2602.03689)
- Método: seletor LLM (Qwen 3-7B, LLaMA 8B, LoRA) com GRPO; recompensa de dificuldade para o leitor + relevância + contagem; depois ajusta o gerador.
- Número (MuSiQue, EM de resposta): LLaMA-8B 8,9 (SFT) → 12,5. Não mede seleção.
- Alerta: o extrator achou números do texto que não batem com as tabelas.
- Lido: extrator, quase inteiro.

### 2.3 Recuperação aberta (ganho grande, mas outro problema)

**J. Contrastive Evidence Exploration**. CIKM 2026. [arXiv 2609.07050](https://arxiv.org/abs/2609.07050)
- Método: sem treino; Qwen 7B gera sondas condicionadas na evidência e "facetas" que distinguem cada passagem das vizinhas; escolha por cobertura.
- Número (MuSiQue, todos os apoios no top-10): **57,0 × 39,2** (melhor rival, LameR); R@5 72,93 × 60,49. Sem exploração em passos: 36,5. Sem variância.
- Lido: extrator.

**K. EviReform**. 2026, preprint. [arXiv 2608.13006](https://arxiv.org/abs/2608.13006)
- Método: sem treino; LLM escreve consultas residuais; densa + propagação em grafo.
- Número (MuSiQue): cadeia no top-5 46,9 × 35,2 (CatRAG); EM de resposta +4,0 [1,9; 6,1] sobre GeAR.
- Lido: extrator, parcial.

**L. TreeHop**. 2025, preprint v3. [arXiv 2504.20114](https://arxiv.org/abs/2504.20114)
- Método: atualiza o embedding da consulta a cada salto com portas treinadas sobre BGE-m3 congelado; cadeias sintéticas de perguntas simples.
- Número (MuSiQue): recall 53,7 × 54,1 do iterativo com LLM 8B, muito mais rápido. Sem a porta de esquecer, 52,0 → 48,1.
- Lido: extrator, parcial.

### 2.4 Periféricos

| Trabalho | Nota | Lido |
|---|---|---|
| Rubric4Setwise, 2026, [arXiv 2607.19747](https://arxiv.org/abs/2607.19747) | conjunto por rubricas; usa a resposta de referência (teto, não método); sem MuSiQue separado | extrator, parcial |
| Rank4Gen, 2026, [arXiv 2601.11273](https://arxiv.org/abs/2601.11273) | Qwen3-8B com SFT + DPO; MuSiQue só no treino | extrator |
| RAGCompass, 2026, [arXiv 2611.05596](https://arxiv.org/abs/2611.05596) | escolhe o recuperador, não passagens; cabeça de comparação +1,4 de F1 | extrator, parcial |
| S2G-RAG, ACL 2026, [ACL](https://aclanthology.org/2026.acl-long.1185/) | juiz de suficiência; não usa MuSiQue no resumo | resumo |
| RankGap-RAG, CIKM 2026 (ACM) | sem treino, discordância bi × cross-encoder para reescrever consulta; trecho cita +9,7 no MuSiQue (métrica não vista) | só trecho do Scholar |
| Candidate Utilization Gap / Candidate Evidence Reranking, 2026, Research Square | seletor com RL e reordenação por trajetória | só trecho do Scholar |
| Submissão no OpenReview [vuh798aNjV](https://openreview.net/forum?id=vuh798aNjV) ("SGSetW reranking", valorador de conjunto treinado) | **não lida**: OpenReview pediu verificação humana | só trecho do Scholar |

## 3. Os 5 que mais merecem ficha completa

1. **PAGE-RAG**: atributos baratos de grafo treináveis sobre reordenador ajustado, com ablação e linha de base justa. É o que mais informa o braço "iterativo + ligações": o ganho cai de +10 para +1,25 quando o codificador é ajustado [leitura nossa dos números dos autores].
2. **SPARE-RAG**: pool fechado e seletor condicionado no estado; o seletor neural não muda a cadeia completa. Ler para saber o que não repetir e como medem cobertura.
3. **GNN-Ret / RGNN-Ret**: a ablação do rótulo por passo (+3 a +4) é barata de testar no nosso iterativo. Conferir qual rótulo usamos. O número é de resposta, não de seleção.
4. **Contrastive Evidence Exploration**: maior ganho de cobertura completa no MuSiQue (+17,8). A ideia de "o que distingue esta passagem das vizinhas" ataca iscas [hipótese nossa]; exigiria LLM offline.
5. **Gumbel Reranking**: única perda de conjunto de ponta a ponta com revisão por pares entre os achados; ganho pequeno, e a ficha deve conferir a tabela.

Nenhum dos cinco demonstra ganho forte no nosso cenário exato.

## 4. Correntes atuais [síntese nossa, sobre o que vi, somado ao mapa]

| Corrente | Exemplos | Ganho típico no MuSiQue | Cabe numa T4? |
|---|---|---|---|
| Seletor condicionado no estado, treinado | MECS, S²LMR, SPARE-RAG | grande contra nota independente (MECS), nulo no seletor do SPARE | sim |
| Nota de conjunto / perda de conjunto | SetCE, Gumbel, SCP | pequeno | sim, versões pequenas |
| LLM que escolhe o conjunto (SFT, DPO, RL) | SetR, DPS, OptiSet, Rank4Gen, BAR-RAG | resposta em poucos pontos; DPS anuncia muito mais em F1 | em geral não |
| Grafo de entidades + ranqueador leve | PAGE-RAG, GNN-Ret, EGR | grande sem ajuste, pequeno com ajuste | sim |
| Laço com LLM (sondas, consultas residuais, reparo) | J, K, SPARE (reparo), GBR | o maior, em recuperação | inferência, não treino |
| Sinais internos de LLM | RSRank, CoRe-R, QRRanker | 2 a 5 pontos | não (8B) |
| Treino nos próprios erros / negativos | Qiu, Recursive Dense Retrieval, CausalNeg ([2606.01304](https://arxiv.org/abs/2606.01304), só trecho, sem MuSiQue visto) | ver mapa | sim |
| Destilação LLM → cross-encoder pequeno para conjunto | nenhum achado | - | - |

## 5. Consultas feitas

**Busca na web:**
1. multi-hop reranking evidence set selection MuSiQue 2026 arXiv state-conditioned reranker
2. distill LLM into small cross-encoder multi-hop passage set selection MuSiQue 2026
3. listwise set-level loss reranker multi-hop supporting passages exact match MuSiQue 2025
4. counterfactual data augmentation hard negatives multi-hop evidence retriever MuSiQue 2026
5. reinforcement learning passage selector multi-hop evidence reranker reward answer MuSiQue 2026
6. entity graph GNN reranker multi-hop QA MuSiQue supporting paragraph selection 2026
7. 11M parameter retriever surpasses 600M cross-encoders MuSiQue
8. reranker reasoning paths / evidence chain cross-encoder MuSiQue 2025 ACL EMNLP
9. set-wise passage selection trained with LLM labels MuSiQue small reranker
10. joint passage reranking autoregressive multi-hop dynamic oracle 2025 2026
11. Hopwise / hop-aware reranker MuSiQue all-support recall
12. in-context reranker reads all passages jointly MuSiQue EMNLP 2026
13. DualView 2605.18767
14. OpenReview ICLR 2026 evidence selection submodular coverage MuSiQue
15. "support F1" MuSiQue 2025 selector over Beam Retrieval
16. ACL 2026 sentence evidence selector distilled MuSiQue
17. RL-trained reranker GRPO evidence set reward MuSiQue
18. RePair 2608.29604 (é imagem-texto: descartado)
19. RCER 2610.19398
20. chain length cross-encoder second gold distractor chain-aware negatives MiniLM
21. Rank4Gen / set-aware reranker preference optimization MuSiQue
22. synthetic multi-hop training data reranker small encoder MuSiQue
23. ModernBERT / DeBERTa pruner multi-hop exact match
24. 2026 ACL iterative reranker beam MuSiQue
25. decompose-then-rerank all gold passages MuSiQue
26. RSRank representational shifts
27. iterative cross-encoder exact match beats Beam Retrieval 79.31
28. set cross-encoder / pairwise passage interaction MuSiQue
29. RankGap-RAG; SGSetW; SPARE-RAG

**Google Scholar (abriu sem CAPTCHA; só primeira página):**
- multi-hop evidence selection reranker MuSiQue (desde 2025)
- MuSiQue cross-encoder hard negatives supporting passage selection distillation
- "MuSiQue" "set selection" reranker reinforcement learning
- "RankGap-RAG"; SG-SetW set-wise reranking
- "supporting paragraphs" MuSiQue "exact match" selector
- multi-hop reranker "reinforcement learning" "passage set" (desde 2026)
- counterfactual OR adversarial training multi-hop reranker "bridge entity"
- MuSiQue sufficiency-aware reranker "full chain" (sem resultados)
- MuSiQue "hop-level" OR "decomposition labels" reranker iterative

**Não feito:** citações de Beam Retrieval, MECS e SetR; segunda página das buscas; listagem direta do ACL Anthology e do OpenReview.
