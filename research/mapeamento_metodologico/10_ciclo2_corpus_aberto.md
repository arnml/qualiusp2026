# Ciclo 2, direção: multi-salto em corpus aberto com modelos pequenos (2027-01-02)

**Leitura.** "Extrator" = página HTML/abs lida pelo WebFetch, que resume com um modelo pequeno; não li o texto bruto.
"Busca" = só o resumo do buscador. Nenhum número foi conferido por pessoa. A busca não foi exaustiva.

## Resposta curta

- Há folga grande, mas o espaço foi ocupado no fim de 2026. **O método óbvio (treinar o recuperador nos próprios
  estados, encoder de 0,6B com LoRA) já está publicado**: On-Policy State Training
  ([2610.40409](https://arxiv.org/html/2610.40409v1), 29/10/2026, sem aviso de retirada; extrator).
- **Não vi candidata com chance alta de ganho forte e novidade clara.**

## Réguas no corpus MuSiQue do HippoRAG (11.656 passagens, 1.000 perguntas)

| Método | R@5 | C@5 (todas as evidências nas 5) | Fonte |
|---|---|---|---|
| Denso congelado (Qwen3-0.6B) | 55,1 | 18,9 | 2610.40409 |
| MDR | 58,3 | 31,9 | 2610.40409 |
| On-policy, 0,6B, LoRA r16, 1.800 perguntas | 73,5 (5 sementes) | 49,3 | 2610.40409 |
| GRITHopper-7B | 78,55 | não vi | [2612.18472](https://arxiv.org/html/2612.18472) (extrator) |
| RDR-8B (árvore; 4,75 M amostras, 32×A100) | 80,14 | não vi | 2612.18472 |

Avisos: IN-Retriever ([2611.18617](https://arxiv.org/html/2611.18617), sem treino, Qwen3-4B) relata 76,45 de R@5 no
MuSiQue, mas não informa o tamanho do corpus. RDR e On-Policy podem usar protocolos diferentes; não conferi.

Folga medida no On-Policy (extrator):
- 4 saltos: C@5 abaixo de 10%.
- 89% dos estados no 4º passo (70% no 3º) contêm passagem não ouro.
- Apagar as passagens erradas do estado sobe o acerto com encoder teacher-forced de 20,8% para 32,1% (+11,3).
- Mesmo com histórico limpo, 4 saltos acerta só 57% (19% contaminado). O encoder também limita.
- Feixe quase não ajuda o on-policy (50,5 → 50,7).
- HotpotQA-Long C@10 29,6 e 2Wiki-Long C@5 27,7 (300 perguntas cada, geradas por LLM).

## Candidata 1: estado ramificado, resistente à contaminação

1. **Problema e métrica:** perguntas de 3–4 saltos; C@5 no corpus acima.
2. **Base e folga:** On-Policy C@5 49,3; +11,3 na contrafactual de estado limpo (é acerto por passo, não C@5).
3. **Ideia:** o MuSiQue anota o grafo da pergunta. Em vez de consultar com toda a cadeia, treinar consultas
   condicionadas só no **pai** do próximo salto (pergunta + uma passagem, ou nenhuma), expandir cada nó da fronteira e
   fundir. Um erro fica preso no seu ramo, e perguntas com ramos que convergem deixam de ser forçadas em cadeia.
   - **Parecidos:** [TreeHop](https://arxiv.org/html/2504.20114v1) já gera a próxima consulta por passagem, sem LLM
     (busca; cerca de 48% de recall no MuSiQue, outro protocolo). RDR já usa árvore treinada, mas com o caminho no
     estado. MDR, On-Policy e Beam Retrieval usam a cadeia inteira. Não achei treino por pai anotado em encoder de
     texto, mas só fiz uma busca sobre isso. A novidade é **pequena a média**.
4. **Custo:** encoder 0,6B com LoRA. O artigo treina em 37–60 min numa 4090; palpite de 2–4 h por braço na T4.
   Código publicado ([repositório](https://github.com/yausankit/on-policy-state-training)), **sem pesos e sem licença
   declarada**.
5. **Teste que mata:** teacher forcing, cadeia inteira contra só o pai, mesmos dados e semente, e avaliar a posição do
   próximo ouro com estados ouro **e** com uma passagem errada injetada. Depois, C@5 com inferência ramificada. Matar se
   em 3–4 saltos o C@5 subir menos de 5 pontos sobre a cadeia, ou se não alcançar o On-Policy reproduzido.
6. **Chance de ganho forte:** **baixa a média.** A contaminação está medida, mas o on-policy já recupera parte dela, e
   sem o histórico pode faltar contexto para saber qual relação vem a seguir.

## Candidata 2: leitura treinada da árvore (recuperador pequeno + cross-encoder de conjunto)

1. **Problema e métrica:** escolher as 5 passagens a partir de todas as visitadas por uma árvore; R@5 e C@5.
2. **Base e folga:** On-Policy C@5 49,3. **A folga não está medida:** nenhum dos artigos informa quanto das evidências
   está no conjunto candidato da árvore. No RDR-8B, trocar a leitura importa mais que trocar a busca (32,2 no estado
   terminal contra 53,9 na leitura global, média multi-salto).
3. **Ideia:** juntar os candidatos de uma árvore rasa do 0,6B e passar o nosso seletor iterativo (MiniLM), treinado nos
   candidatos dessa árvore, com as notas por estado como entrada extra.
   - **Parecidos, e muitos:** Beam Retrieval e MDR (reclassificador de cadeias); RDR (leitura analítica, montagem de
     conjunto, juiz de 27B que ganha 2,3–10,2 de R@5); HSI (modelo de salto sobre grafo, busca); MAG. A novidade é
     **baixa**: seria no máximo uma comparação bem feita.
4. **Custo:** índice de 11,6 mil passagens cabe fácil; 1–2 h de recuperador e 1–3 h de cross-encoder na T4 (palpite).
5. **Teste que mata (o mais barato daqui):** rodar a árvore com o denso congelado e depois com o on-policy e medir a
   fração de perguntas com **todas** as evidências no conjunto candidato (até ~50). Se passar menos de 15 pontos do C@5
   da leitura simples da mesma árvore, matar.
6. **Chance:** **média** de ganho numérico sobre a cadeia gulosa; **baixa** de ser aceito como método novo.

## Não propor

- Treino nos próprios estados ou DAgger para recuperador multi-salto: feito (2610.40409; Q-RAG,
  [2511.07328](https://arxiv.org/pdf/2511.07328), com RL, busca).
- Atualizar o vetor de consulta sem LLM: TreeHop, MDR, IN-Retriever.
- Grafo de nomes sem LLM com caminhada: HSI, SAG2, LinearRAG, SPRIG (busca). O On-Policy reporta grafos abaixo de MDR
  nos corpora longos (alguns reduzidos).
- Mais dados num 0,6B (o On-Policy usou só 1.800 perguntas): provável ganho, mas é linha de base, não método.

## Escolha

**Nenhuma como aposta de "ganho forte com método próprio".** Se for obrigatório ficar em corpus aberto: rodar primeiro o
teste da candidata 2, que é barato e mede o teto, e só depois a candidata 1. Antes de qualquer uma, reproduzir o
On-Policy na T4 (49,3 de C@5), porque sem pesos publicados a linha de base é nossa.

Não conferido: recall@100 de qualquer método; C@5 de RDR e GRITHopper neste corpus; texto completo do RDR (li até o
caractere 130 mil de 190 mil); citações dos dois artigos de 2026.
