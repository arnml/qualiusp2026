# Ciclo 2, direção custo: trocar o LLM do laço multi-salto por modelos pequenos (2027-01-02)

**Conclusão: nenhuma.** "Modelo pequeno no lugar do LLM, qualidade parecida, custo muito menor" já foi publicado nas quatro formas (escrever a próxima consulta, planejar uma vez, parar/rotear, destilar o agente). A busca foi curta, não exaustiva.

**Leitura dos números:** "extrator" = resposta de um modelo pequeno sobre a página HTML do arXiv (não li o texto, não conferi tabelas). "busca" = só o trecho do buscador. Nenhum número foi conferido por uma pessoa. Nenhum dos 10 artigos lidos por extrator mostra aviso de retirada na página abs (2408.04259, 2503.07519, 2504.04915, 2504.20114, 2510.14337, 2602.05728, 2604.04651, 2604.23783, 2606.02488, 2608.13237).

## Já feito

| Forma | Trabalho | Resultado (extrator) |
|---|---|---|
| Próxima consulta sem LLM | [EfficientRAG](https://arxiv.org/html/2408.04259) (DeBERTa-large) | MuSiQue: 3,62 s contra 9,68 s (3 iterações de Llama-3-8B), mas recall 49,5 contra 58,3 (6 contra 17 trechos) |
| | [TreeHop](https://arxiv.org/html/2504.20114) (0,18B, atualiza o vetor) | MuSiQue: recall 53,7 contra 54,1 do laço 8B; cadeia completa 27,7 contra 31,6; 0,2 s contra 4,7–7,3 s |
| Codificador treinado no lugar de decomposição | [GRITHopper](https://arxiv.org/html/2503.07519) (EACL 2026) | Hits@1 por salto no MuSiQue: BeamRetriever (DeBERTa) 62,8; GPT-4o decompondo 51,8; GRITHopper-7B 76,4 |
| Planejar uma vez, nada de LLM por salto | [CompactRAG](https://arxiv.org/html/2602.05728) (RoBERTa-base + Flan-T5-small) | MuSiQue: 41,2 contra 32,4 (IRCoT) e 40,0 (Iter-RetGen); 1,9 mil tokens contra 10,2 mil e 4,7 mil. Usa base de QA construída offline com LLM |
| Decompositor pequeno | [Collab-RAG](https://arxiv.org/html/2504.04915) (3B) | MuSiQue EM 25,4, igual a um 32B como decompositor |
| Agente destilado | [Search, Do not Guess](https://arxiv.org/html/2604.04651) (1,7B) | MuSiQue F1 29,2 contra 32,0 (8B) e 32,5 (32B) |
| Parar | [S2G-RAG](https://arxiv.org/html/2604.23783) (ACL 2026), [Stop-RAG](https://arxiv.org/html/2510.14337), [juiz 2B](https://arxiv.org/html/2608.13237) | Stop-RAG: +0 a +3 EM sobre iterações fixas |
| Rotear | [RASER](https://arxiv.org/html/2606.02488) (sem chamada extra de LLM) | 39–57% dos tokens do braço caro, a até 0,026 de F1 (PRUNE) |

## Candidatas (as três menos mortas)

### 1. Escrevedor pequeno do próximo salto, treinado na decomposição anotada do MuSiQue
1. **Problema e métrica:** recuperação em corpus aberto; recall de todos os apoios com o mesmo número de trechos, mais segundos e tokens por pergunta.
2. **Base e teto:** laço 8B com recall 58,3 e SelfASK 60,4, contra 49,5 do EfficientRAG (Tabela 2 dele, extrator). **Teto no mesmo protocolo: não achei medido.** O GRITHopper sugere que há espaço, em outra métrica.
3. **Ideia e novidade:** LoRA em modelo de ~0,5–1,5B que escreve a subpergunta resolvida, com alvo anotado em vez de rastro de LLM. Novidade pequena. Parecidos: EfficientRAG, Collab-RAG, TreeHop, GRITHopper, [Syfer](https://arxiv.org/pdf/2608.13160v1) (busca).
4. **Custo (palpite):** 20–40 h de T4; MuSiQue.
5. **Teste que mata:** 500 perguntas de dev, sem treino: subperguntas anotadas com respostas preenchidas contra um laço 7B quantizado, mesmo recuperador e mesmo K. Se o oráculo não passar o LLM por **10 pontos**, abandonar (o modelo treinado fica abaixo do oráculo).
6. **Chance: baixa.** Ganho de custo existe, mas já foi mostrado; superar o TreeHop em custo e o laço em qualidade ao mesmo tempo é pouco provável.

### 2. Um LLM só na resposta: decompositor local pequeno + leitor extrativo + cross-encoder nosso
1. **Problema e métrica:** QA multi-salto em corpus aberto; EM/F1 contra chamadas, tokens e latência.
2. **Base e teto:** CompactRAG, 41,2 no MuSiQue com 2 chamadas e 1,9 mil tokens (extrator). Em chamadas ao modelo grande sobra ir de 2 para 1. Teto de acerto: não medido.
3. **Ideia e novidade:** CompactRAG sem a base de QA offline e sem o LLM na decomposição. É uma combinação de peças conhecidas; o próprio CompactRAG mata a ideia central.
4. **Custo (palpite):** 20–30 h de T4.
5. **Teste que mata:** decomposição anotada + extrator pronto sobre passagens cruas, contra laço 7B. Se ficar mais de **2 pontos de F1** abaixo, abandonar (nem com plano perfeito empata).
6. **Chance: média para custo contra um laço ingênuo, baixa como contribuição.**

### 3. Juiz de parada/roteamento pequeno
1. **Problema e métrica:** número de buscas ou tokens com EM não inferior (margem de 2 pontos).
2. **Base e teto:** no Search-R1 com HotpotQA, o [juiz 2B](https://arxiv.org/html/2608.13237) (extrator) cortou 3,7% das buscas (2,60 → 2,51; EM 44,9 → 44,25). O oráculo que preserva EM corta 25% (200 perguntas, exploratório); o oráculo de acerto dá +5 de EM.
3. **Ideia e novidade:** juiz treinado na cadeia anotada do MuSiQue em vez de rótulos de LLM. Área cheia: S2G-RAG, Stop-RAG, TASR, Adaptive-RAG, RASER. A busca também trouxe o caso do [Hi-Q](https://arxiv.org/pdf/2608.30468), em que o roteador do Adaptive-RAG não bateu "sempre multi-salto" (busca).
4. **Custo (palpite):** 15–25 h de T4.
5. **Teste que mata:** oráculo de parada num laço próprio no MuSiQue. Se cortar menos de **40% dos tokens** com o mesmo EM, abandonar.
6. **Chance: baixa.** O teto de custo é menor que 2× e o realizado fica longe do oráculo.

## Escolha

**Nenhuma.** O ganho forte de custo contra um laço com LLM é real, mas já está publicado, e o que sobra é combinação ou uma margem pequena. Se o autor quiser insistir em custo, o único teste barato que eu rodaria é o oráculo da candidata 1, porque mede um teto que não achei publicado; mesmo passando, é trabalho incremental contra TreeHop e EfficientRAG.

**Ressalva:** os números vêm de recuperadores, corpora e leitores diferentes e não são comparáveis entre linhas da tabela.
