# Ciclo 2: problemas multi-salto vizinhos com folga (2027-01-02)

**Resposta:** na direção pedida (vizinhos, fora da seleção de passagens) **nenhuma** candidata junta folga grande, pouca
disputa e método nosso. Há um teste barato que vale fazer (C1), mas C1 é seleção de passagens com outro nome.

**Como li:** "extrator" = a página passou por um modelo que resume e responde (WebFetch), às vezes cortada; "busca" = só
o resumo gerado pela ferramenta de busca. **Nenhum artigo foi lido linha a linha.** Conferir todo número antes de usar.
Nada disso foi buscado de forma exaustiva. Nenhum dos três principais mostrava aviso de retirada na página lida.

## C1. Cadeia completa sob orçamento de tokens (compressão para leitor pequeno)

1. **Problema e métrica:** escolher, nos 20 parágrafos do MuSiQue, o que cabe em 512 tokens. Métrica: fração de perguntas
   com a cadeia anotada inteira dentro do orçamento (PCR). Secundária: F1 de resposta com leitor de 7B.
2. **Base e teto** ([ProofKV, arXiv 2612.14415](https://arxiv.org/html/2612.14415), v1 de 09/12/2026, não revisado;
   extrator, primeiros ~100 mil caracteres): 500 perguntas de teste da amostra do IRCoT. Nota independente 27,0; o
   iterativo dos próprios autores 45,0; ProofKV 46,0; teto com a cadeia anotada 79,4 (20,6% das cadeias não cabem). Os
   autores atribuem 26,2 pontos da distância a erro de nota. Os spans do MuSiQue são parágrafos.
3. **Ideia:** nosso seletor iterativo (reler pergunta + escolhidos), com o tamanho do parágrafo entrando na escolha.
   **Já feito:** o ProofKV não condiciona a nota no que já escolheu (até onde o extrator viu), mas tem um iterativo.
   Beam Retrieval é o mesmo seletor sem orçamento e não aparece como base. Orçamento de tokens com seleção de evidência
   está disputado: [AdaGATE 2605.05245](https://arxiv.org/html/2605.05245),
   [TRIDENT 2612.25259](https://arxiv.org/html/2612.25259), [2612.09880](https://arxiv.org/abs/2612.09880) (busca).
   **Novidade: baixa.**
4. **Custo:** nosso modelo já treinado; avaliação em menos de 1 h (palpite). F1 com Qwen2.5-7B quantizado: algumas horas.
5. **Teste que mata:** encher 512 tokens (tokenizador do leitor) com as escolhas do seletor atual, nas mesmas 500
   perguntas e com a mesma definição de PCR. **Matar se PCR < 56** (menos de 10 acima de 46,0). Também matar como
   contribuição se "preencher sem considerar tamanho" empatar (< 3 pontos) com a versão que considera. Antes, conferir se
   essas 500 perguntas nunca entraram em escolha nossa e pré-registrar.
6. **Chance de número forte: média-alta** (inferência: o iterativo nos dá 12 a 26 pontos sobre uma passada, e o Beam
   Retrieval chega a 79 de conjunto exato com DeBERTa grande; não medimos sob este orçamento). **Chance de ser método
   novo: baixa.** É ganhar de uma base fraca recém-publicada.

## C2. Verificar se um conjunto de evidências sustenta uma resposta multi-salto

1. **Problema e métrica:** dizer se a evidência sustenta o salto posterior; AUC no MuSiQue.
2. **Base e teto** ([Verification Without Sufficiency, 2608.00585](https://arxiv.org/html/2608.00585v1), extrator):
   NLI pronto, trecho a trecho, 0,560; condicionado na subpergunta de um Qwen2.5-7B 0,637; com a decomposição anotada
   0,840 (no resumo, 0,546 → 0,840 no salto posterior).
3. **Ideia:** verificador pequeno treinado sobre a cadeia (pergunta + passagens juntas), sem decompositor. Os autores não
   têm base multi-premissa treinada e não rodaram a decomposição iterativa (seção de limitações, extrator).
   **Já feito perto:** [RINSE 2609.37469](https://arxiv.org/html/2609.37469) (0,813 de acerto em pares de suficiência no
   MuSiQue, outra métrica), [ESBT 2609.01687](https://arxiv.org/abs/2609.01687) (LoRA em 3B), e o próprio MuSiQue-Full.
4. **Custo:** poucas horas de T4 por treino (palpite); MuSiQue-Full, e 2Wiki para transferência.
5. **Teste que mata:** cross-encoder ajustado lendo as passagens concatenadas, sem condicionamento. Se já passar de 0,84,
   o problema se resolve com supervisão trivial. Controle obrigatório: pares com o mesmo número e tamanho de passagens
   (em outra construção, só contar parágrafos deu 0,979 de AUROC,
   [2609.32269](https://arxiv.org/abs/2609.32269v1), busca).
6. **Chance: baixa.** O número sobe muito contra a base publicada, mas a base é um modelo sem treino.

## C3. Leitor pequeno que liga a evidência certa a cada salto

1. **Problema e métrica:** F1/EM de resposta no MuSiQue com a evidência já recuperada.
2. **Base e teto:** [SupportChain 2611.28519](https://arxiv.org/html/2611.28519) (extrator): F1 63,0 com Qwen3.5-9B;
   escolhendo a melhor execução com o gabarito, 69,6; 52,4% das perguntas de 4 saltos sem nenhuma execução certa; os
   autores atribuem a maior parte do erro à leitura.
   [Evidence Interfaces 2607.17108](https://arxiv.org/html/2607.17108v1) (extrator, Qwen2.5-Coder-14B com LoRA): BM25@10
   0,472, bruto 0,562, oráculo 0,692 (tabelas não estritamente pareadas, dizem os autores).
3. **Ideia:** LoRA em leitor de 3B para responder salto a salto citando o trecho, treinado com a decomposição anotada.
   **Já feito perto:** os dois acima; supervisão com distratores competitivos
   ([2612.48128](https://arxiv.org/abs/2612.48128), +3,3 a +10,4).
4. **Custo:** dezenas de horas de T4 (palpite). 5. **Teste que mata:** com passagens anotadas, LoRA salto a salto contra
   LoRA de resposta direta, 1 semente, 500 perguntas; **matar se < 5 pontos de F1**. 6. **Chance: baixa**; área cheia.

## Descartadas

| Direção | Motivo |
|---|---|
| Português | não achei base multi-salto nativa; há [HotpotQA traduzido](https://journals-sol.sbc.org.br/index.php/jbcs/article/view/5801) e um estudo com 140 perguntas geradas (2612.37853). A contribuição seria um recurso, não um método com ganho (busca) |
| Multilíngue | já há XHotpotQA, CocoonBench e 23 Wikipédias; não achei número-base claro para bater (busca) |
| HoVer | queda de 2 para 4 saltos relatada (DeBERTaV3-NLI 77,2 → 60,5, ProgramFC), mas não confirmei o cenário nem o teto; muitos métodos (busca) |
| Tabela + texto | os ganhos recentes achados usam LLM por API; sem base pequena limpa (busca) |
| Atalhos | [RealHop 2609.36984](https://arxiv.org/html/2609.36984v1), auditoria 2612.35738, AgentHop: disputado e é diagnóstico, não ganho |
| Ordem da evidência | depende de ordem anotada; já estudado (ACL 2025, 2607.17108) |

## Escolha

**Nenhuma** como "problema vizinho com método próprio". Se houver uma tarde livre, rodar o teste de C1: é barato e diz se
o seletor que já temos ganha de um número publicado. Mesmo passando, não resolve a novidade, e a banca pode dizer que é
Beam Retrieval com corte de tokens.

**Não feito:** não li o PDF inteiro de nenhum; não abri o código do ProofKV; não conferi como ele conta tokens nem quais
são as 500 perguntas.
