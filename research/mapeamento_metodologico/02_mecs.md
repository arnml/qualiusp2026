# 02. MECS — ficha INCOMPLETA (texto do artigo não lido nesta passagem)

## 1. Identificação
- **Título:** State-Conditioned Evidence Coalition Selection for Multi-Hop Retrieval-Augmented Question Answering
- **Autores:** Xingnan Jin, Yongping Du, Mingyang Li, Binrui Wang (Beijing University of Technology)
- **Venue:** CIKM 2026, publicado, p. 1940–1951, CC BY 4.0
- **Link:** https://doi.org/10.1145/3799682.3840801

## 2. O que foi lido e como
- **Não li o artigo.** A página da ACM respondeu 403 com verificação anti-robô no navegador; não contornei nem tentei o PDF da ACM por outra ferramenta. Não achei preprint, código nem cópia local do PDF (caches, Downloads, Desktop, Documents, Drive).
- **Conferido agora:** metadados no Crossref (título, autores, páginas, licença). Trechos de busca web descrevendo o método.
- **Segunda mão (não conferido por mim):** notas de uma leitura anterior, feita por ferramenta, em `research/tese_2027_01/reading_list.md` (item ★6), em `referencias_conferidas.md` (rascunho no scratchpad) e no adendo 1 do `experiments/exp39_decoy_negatives/PROTOCOL.md`. Marcadas abaixo com **[2ª]**. Não usar no texto da qualificação sem conferir no PDF.

## 3. Método
- **Entrada:** pool local de passagens; escolha passo a passo. **[2ª]** Sempre 4 escolhas. Estado e passagem são codificados separadamente.
- **Modelo:** **[2ª]** bge-large.
- **Ideia (busca web):** pontua o valor marginal de cada candidato dado o conjunto já escolhido; canais de "adicionabilidade" de apoio, continuidade de ponte e consistência da coalizão. **[2ª]** sinais para pontes e contradições.
- **Treino:** preferências par a par sobre estados parciais, derivadas das anotações de apoio (busca web).
- **Negativos:** **[2ª]** apêndice A: ordenados por palavras em comum. A nota anterior **infere** que, com 20 passagens no MuSiQue, isso inclui quase todos os não apoios. Quantidade exata, filtro e mistura: **não sei**.
- **Perdas, pesos, épocas, inferência detalhada, custo:** **não lidos**.

## 4. Resultados
- **[2ª]** Tabela 1, MuSiQue, Full Support Recall (as 4 escolhas cobrem todos os apoios): **MECS 95,26** contra **81,83** (ETS, melhor seletor externo). Não é conjunto exato.
- Busca web: com leitores congelados, melhora cobertura e acerto de resposta em HotpotQA, 2WikiMultihopQA e MuSiQue. Números **não lidos**.

## 5. Análise dos autores e ablações
- Atribuições dos autores ao ganho e às falhas: **não lidas**.
- **[2ª]** Há controles "No-State" e um teste de injeção de distratores. Sem o texto já escolhido na entrada, o resultado cai para **cerca de 89%** (valor lido a olho na Figura 2).
- **Valor de cada sinal** (ponte, contradição, coalizão): **não lido; nenhum número disponível.**

### De onde vem o salto de 81,83 para 95,26 (13,4 pontos)
Decomposição **aproximada e nossa**, sobre números de 2ª mão:

| Parcela | Pontos | O que é |
|---|---|---|
| 81,83 → ~89 | ~7 | diferença que permanece **sem** o estado. 81,83 é outro método (ETS), não o MECS sem estado |
| ~89 → 95,26 | ~6 | o que se perde ao tirar o texto já escolhido |

Ou seja, **o salto inteiro não pode ser creditado à seleção condicionada ao estado**: cerca de metade aparece sem ele. Se essa metade vem do codificador (bge-large), dos negativos, das perdas, dos outros sinais ou do orçamento de escolhas do ETS, **não sei**.

## 6. Limitações e trabalhos futuros dos autores
**Não lidos.** Não se pode afirmar que não existem.

## 7. Crítica nossa (provisória, depende das notas de 2ª mão)
- 95,26 é cobertura com 4 escolhas: **não é comparável** ao nosso conjunto exato (escolher exatamente 2 a 4). Em perguntas de 2 saltos sobram duas escolhas.
- Uma só semente de treino; sem troca de nomes; sem iscas avaliadas à parte; nenhum link de código visto.
- bge-large é cerca de uma ordem de grandeza maior que o nosso MiniLM-L6 (22,7M).
- Falta conferir: se ETS usa o mesmo pool, o mesmo k, o mesmo codificador e os mesmos dados de treino. Disso depende se os ~7 pontos são comparação justa.

## 8. O que modificar (palpites; revisar depois de ler o PDF)
**A. Codificador maior no nosso seletor.**
- Muda: MiniLM-L6 → um cross-encoder médio ou grande, mesmos dados e receita.
- Por quê: apoio fraco; o MECS usa bge-large e metade do salto não vem do estado (mas não isolado).
- Ganho: +3 a +8 em conjunto exato (palpite). Custo: 2 a 6 h de T4 para 3 sementes, uma passada e iterativo (palpite).
- Já feito: uso de codificadores grandes é comum; o MECS é um caso.
- Teste que mata primeiro: uma semente, só uma passada; se subir menos de 3 pontos, parar.

**B. Medir o nosso modelo na métrica deles antes de perseguir o número.**
- Muda: calcular Full Support Recall@4 dos modelos já treinados, por número de saltos.
- Por quê: sem isso não sabemos o tamanho real da distância até 95,26. Não é ganho, é diagnóstico (splits podem diferir).
- Custo: 0 h de T4 se as pontuações por passagem estiverem salvas.
- Mata: se já estivermos perto de 89 a 95, o alvo é o conjunto exato (quantas escolher), não o ranqueamento.

**Não repetir:** treinar com todos os não apoios já é o braço "all" do nosso exp39 (+5,4 sobre aleatórios, descritivo).

## O que falta para fechar a ficha
O PDF (ACM, acesso aberto) salvo à mão pelo autor da pesquisa. Ler: apêndice A (negativos), tabelas de ablação, Figura 2, configuração do ETS, limitações.
