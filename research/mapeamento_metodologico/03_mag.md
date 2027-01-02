# Ficha 03: MAG

## 1. Identificação
- **Título:** MAG: Unifying Retrieval, Reranking, and Search Planning through Shared Parameters
- **Autores:** Dongxu Yang, Yuyu Luo, Youmin Chen, Ying Zhao, Xiaojian Liao
- **Ano/venue:** preprint arXiv 2612.37124, v1 de 22/12/2026, 19 páginas. A listagem não informa venue.
- **Links:** https://arxiv.org/html/2612.37124 · código https://github.com/deeplethe/mag · pesos https://huggingface.co/DeepLethe/MAG-4B

## 2. O que foi lido e como
- HTML do arXiv no navegador: texto completo extraído (83.886 caracteres), com §1–5, Limitações e apêndices A–F (Tabelas 1–26), incluindo o apêndice F com as edições de nome (Tabelas 25 e 26).
- Não li as figuras como imagem; usei as legendas e o texto. Os valores por edição da Fig. 4 são os citados no texto.
- Código: `MODEL_CARD.md`, linhas do `README.md` sobre treino, dados e resultados, e `mag/_core/judge.py`. Os demais arquivos não foram lidos. Na listagem do repositório **não há script de treino do MAG-4B**.

## 3. Método
**Entrada.** Pergunta Q e corpus aberto (MuSiQue: 11.656 passagens). Um agente faz até 8 buscas (média 2,7). Ele mantém uma "cadeia de relações" S: fatos estabelecidos, cada um ligado à passagem de apoio, o que inclui as entidades-ponte.

**Modelo.** Qwen3.5-4B (32 camadas) com **um** LoRA de posto 64 (84,9 M parâmetros treináveis, 1,8%), fundido aos pesos.

**Inferência, por busca**
1. Camadas 1–4: MaxSim (128 primeiras dimensões) + 0,3·BM25, com z-score; ficam 100 passagens.
2. Camada 12: pontua as 100 lendo (Q, S, d), com logit(yes) − logit(no).
3. Camada 32: repontua as 20 melhores; 10 vão ao agente.

**Inferência, ao parar**
- *Pool ranking:* tudo o que foi recuperado, mais BM25 a partir da cadeia e uma expansão, pontuado ponto a ponto.
- *Reparo:* olha o top 5 e, se faltar um salto, escreve até 3 consultas.
- *Seleção:* 4 passos gulosos de "próximo salto" sobre o top 24, em 2 ordens, fundidos com as notas ponto a ponto.

**Treino**
- Dados: MuSiQue (cerca de 3/5), 2WikiMultihopQA (cerca de 1/3) e HotpotQA.
- Três estágios sem seleção de checkpoint: 4.000, 1.200 e 1.200 passos. O último alterna seis tipos de exemplo (Tabela 8): 84.800 pares de relevância nas duas profundidades, 75.200 só na saída rasa, 33.423 consultas de recuperação, 9.978 estados de seleção, 23.375 reparos e 2.166 trajetórias.
- Recuperação: entropia cruzada contrastiva sobre MaxSim, 1 positivo e 7 negativos difíceis de BM25. Âncora (peso 10) nos estados das camadas 1–4.
- Trajetórias: só as que recuperaram todas as passagens-ouro.
- **Negativos de relevância não são descritos no artigo.** O `judge.py` do repositório, que é de um juiz Qwen3-Reranker-0.6B e **não se sabe se gerou os pares do MAG**, usa: positivos = ouros ainda necessários; negativos = 7 sorteados do top 30 do BM25 que não são ouro, mais cada ouro já coberto com probabilidade 0,5; perda BCE sobre logit(yes) − logit(no).

**Custo (RTX 4090).** 7,3 s por pergunta, pico de 13,7 GB (Tabelas 6 e 7). O juiz sozinho leva 860 ms por busca de 100 candidatos em 32 camadas e 635 ms na cascata (Tabela 16).

## 4. Contribuição e resultados
Contribuição: um só conjunto de pesos cobre recuperação, reordenação e planejamento, com papéis separados pela entrada e pela profundidade.

**Tabela 3, MuSiQue, 1.000 perguntas** (k fixo; o modelo não prevê o tamanho do conjunto)

| | R@1 | R@2 | R@5 | R@10 | All@10 |
|---|---|---|---|---|---|
| Agentic SAG2 | 38,21 | 71,99 | 92,20 | 95,39 | 89,1 |
| MAG (4B) | 37,57 | 70,72 | 91,20 | 94,85 | 86,8 |
| IRCoT, 4B sem treino | 33,67 | 47,99 | 61,76 | 78,27 | 52,7 |
| Search-R1 7B | 32,99 | 39,63 | 61,12 | 65,03 | 36,4 |

R@k = fração das passagens-ouro no top k; All@10 = fração de perguntas com **todas** as ouro no top 10.

**Outros números**
- Entrada do juiz (1.320 buscas de saltos posteriores, dev, R@10 de evidência ainda não citada): Q em 32 camadas 50,0; Q em 12 camadas 42,7; Q + consulta atual em 12 camadas 54,0; com a ponte mascarada na consulta, 43,5.
- Juiz de 12 camadas na lista do agente, teste (Tabela 16): Q 78,05; Q+consulta 88,32; estado 87,62. No All@10 final: 84,0; 85,1; 85,3.
- Cascata: uma busca só, camada 12 nas 100 = 65,3; top 20 repontuado = 69,7; camada 32 nas 100 = 70,6 (Tabela 11).

## 5. Análise dos autores e ablações
**A que atribuem o ganho:** à informação na entrada (a ponte) mais que à profundidade, e ao tamanho e treino do reranker 4B, **não** ao compartilhamento de pesos (§4.4).

| Peça | Valor (R@10) | Fonte |
|---|---|---|
| Pool ranking | +2,5 sobre a lista do agente (All@10 78,5 → 83,9) | Tab. 9 |
| Reparo + seleção | +1,2 (All@10 → 86,8) | Tab. 9 |
| Estado depois das buscas | −5,7 sem ele; 3,3 em 2 saltos, 10,9 em 4 | §4.2, Tab. 20 |
| Estado em todos os estágios, teste | 94,9 → 88,2 (All@10 86,8 → 71,8) | Tab. 19 |
| Treinar e usar sem cadeia (dev) | 92,18 → 81,24 | Tab. 24 |
| Três adaptadores em vez de um | +0,7 no teste [0,1; 1,2]; dev +1,6, All@10 +3,8; memória 20,9 contra 13,7 GB | Tab. 2, §4.4 |
| bge-m3 + bge-reranker no lugar dos estágios 1–2 | lista final igual (94,7); lista do agente 84,4 contra 90,9 | Tab. 10 |
| bge-reranker afinado nos pares do MAG | 3,7 abaixo na lista do agente (dev) | C.1 |
| Base 0.8B / 2B / 4B | R@10 86,7 / 90,8 / 94,8; All@10 72,5 / 78,1 / 86,8 | Tab. 15 |

**O que o registro precisa conter (Tabela 24, dev, R@10 final / lista do agente):** cadeia 92,18 / 87,17; passagens citadas 92,11 / 85,78; histórico de consultas 91,37 / 85,75; só a consulta atual 91,38 / 84,77.

**A que atribuem a falha:** o agente para um salto cedo demais (principal fonte de erro); compartilhar o adaptador custa recall; juízes rasos ordenam mal, apesar de AUC alta (12 camadas: 0,995 contra 0,998 em pares).

### Apêndice F: edições do nome-ponte
Edita-se a **cadeia** (o estado), não as passagens. Edições: trocar a ponte por uma resposta do mesmo tipo de outra pergunta; apagar menções à ponte; remover as palavras da relação; usar a cadeia de outra pergunta; embaralhar as linhas.

Variação de AUC (Tabela 25). Pares MuSiQue: 13.160, 1.316 positivos, 9 negativos de BM25.

| MuSiQue | 4 camadas | saída 12 | completo |
|---|---|---|---|
| AUC intacta | 0,734 | 0,870 | 0,931 |
| Sem estado | −0,109 | −0,080 | −0,065 |
| Ponte trocada | −0,060 | −0,058 | −0,063 |
| — positivos que contêm a ponte | −0,177 | −0,160 | −0,130 |
| — positivos que não contêm | +0,025 | +0,011 | −0,016 |
| Ponte apagada | −0,058 | −0,047 | −0,033 |
| **Relações removidas** | 0,000 | −0,008 | **−0,015** |
| Cadeia de outra pergunta | −0,125 | −0,101 | −0,103 |
| Linhas embaralhadas | 0,000 | −0,007 | −0,002 |

- Pares construídos (5.340, 534 positivos, majoritariamente 2Wiki e Hotpot), juiz completo: intacta 0,997; sem estado −0,147; ponte trocada −0,161; relações removidas −0,007.
- Só cerca de 40% dos positivos do MuSiQue contêm a ponte. Casamento de string sozinho dá AUC 0,873 nos construídos e 0,600 no MuSiQue.
- Modelos não treinados para a tarefa também dependem da ponte (Tabela 26, MuSiQue, ponte trocada): Qwen3.5-4B base −0,098; bge-reranker −0,055; Mistral-7B −0,090. Nos construídos a queda vai até −0,260.
- *Activation patching:* a ponte é lida nos próprios tokens até a camada 6, nos tokens da passagem por volta da 8, e na posição de pontuação só depois da 11 (saída) ou a partir da 20 (completo).

## 6. Limitações e trabalhos futuros (dos autores)
Da seção "Limitations", após a §5:
- só perguntas multi-salto em inglês sobre Wikipédia e uma família de modelos (Qwen3.5);
- o estado importa para perguntas encadeadas, não para comparações;
- a suficiência da consulta depende de o agente manter o estado e usá-lo para formular consultas;
- o adaptador único custa recall;
- a comparação com o SAG2 usa os registros dos autores dele, sem reexecutar as APIs;
- o agente às vezes para um salto antes (principal erro);
- com milhões de passagens, os vetores por token vão para a memória do hospedeiro, com índice aproximado.

**Trabalho futuro proposto:** apenas estender o MAG a outras arquiteturas, famílias e idiomas.

## 7. Crítica (nossa)
- **Não comparável ao nosso número.** Corpus aberto de 11.656 passagens, agente de várias buscas, k fixo e R@10/All@10. Nós temos um pool de ~20 e conjunto exato com 2 a 4 passagens. All@10 de 86,8 não diz nada sobre nosso ~39%.
- **Escala fora do nosso orçamento:** 4B contra 22,7 M; mais de cem mil pares de relevância de três conjuntos contra 1.000 perguntas.
- **Comparação desigual:** o MAG treina no MuSiQue e os baselines não (os autores dizem isso). As margens de "equivalência" são as menores em que o teste passa, ou seja, não foram fixadas antes. O MAG perde de forma significativa em R@2 (−1,3) e All@10 (−2,3).
- **Semente:** o modelo publicado (94,85) foi o melhor das três (94,18 e 94,81), embora os autores digam que foi o primeiro treinado. Os intervalos da Tabela 3 não incluem variação de treino.
- **Controle ausente para iscas:** não há negativos "mesma ponte, relação errada" medidos à parte. A troca de ponte mexe no estado e mantém as passagens. A queda pequena ao remover relações sugere que o juiz usa muito o nome e pouco a relação, o que é exatamente o que uma isca explora. Isso é **inferência nossa**: remover palavras da relação na cadeia não mede o uso da relação escrita em Q.
- **Conversa com o nosso resultado:** a dependência do nome é compatível com os +7,8 do experimento de renomear, mas não o replica.
- **Negativos de treino não documentados**, e não achei o script de treino do modelo publicado.

## 8. O que modificar para ganhar no nosso cenário
Ganhos e custos abaixo são **palpites**.

### P1. Negativos por contraste de estado (o estado muda, a passagem não)
- **Muda:** no seletor iterativo, além dos pares normais, treinar com o **mesmo** candidato-ouro do 2º salto em duas condições: estado correto → 1; estado com a ponte trocada (passagem anterior de outra pergunta, ou nome substituído de forma consistente) → 0. Usar a decomposição do MuSiQue para saber onde está a ponte.
- **Por que ganharia:** força a decisão a depender do par estado–candidato, não da semelhança de nome com Q. Difere das iscas como negativos (−1,4), que trocavam o candidato. Apoio no artigo: trocar a ponte derruba 0,130 de AUC nos positivos que a contêm, e o sinal é localizável. Não há no artigo medida de ganho **por treinar** assim.
- **Ganho esperado:** +1 a +3 em conjunto exato. Incerto, e abaixo do "ganho forte" que buscamos.
- **Custo:** 3–6 h de T4 (2 braços, 3 sementes).
- **Já feito:** o artigo edita o estado só como diagnóstico; ablações "sem estado" existem. Não busquei na literatura o treino contrafactual de estado.
- **Experimento que mata (≈1 h, sem treino):** no nosso seletor atual, trocar a ponte no estado e, à parte, remover as palavras da relação de Q. Medir AUC/conjunto exato nas perguntas com iscas. Se a ponte trocada quase não mudar a nota, o modelo nem usa o estado, e o contraste tem de ser repensado; se ele já se comportar como o esperado (ouro despenca, isca não sobe), não há o que ganhar.

### P2. Escalar os dados de treino supervisionado
- **Muda:** sair de 1.000 perguntas para todo o treino do MuSiQue, com todos os não apoios como negativos, e acrescentar as sub-perguntas (já com a ponte preenchida) como pares de um salto. Manter o MiniLM.
- **Por que ganharia:** o MAG usa dezenas de milhares de pares do MuSiQue e sub-perguntas no treino de recuperação; o nosso "todos os negativos" já deu +5,4. O artigo não tem curva de quantidade de dados, então o apoio dele é indireto.
- **Ganho esperado:** +8 a +15 em conjunto exato. É a aposta mais forte, mas muda o regime "1.000 perguntas" e é engenharia, não método novo.
- **Custo:** 4–10 h de T4 (pontuação única); o iterativo é mais caro.
- **Já feito:** treino no MuSiQue completo é o comum na área; usar a decomposição como supervisão também (o MAG faz).
- **Experimento que mata (≈1–2 h):** curva com 1k, 2k e 4k perguntas, 1 semente. Se o conjunto exato nas perguntas com iscas não subir de 1k para 4k, o gargalo não é dado.

### P3. Cascata: MiniLM filtra, um reranker maior decide o conjunto
- **Muda:** MiniLM corta o pool de 20 para ~8; um modelo de ~0,6B (ex.: Qwen3-Reranker-0.6B com LoRA) escolhe iterativamente dentro desses.
- **Por que ganharia:** no artigo, filtro raso + top 20 em profundidade recupera quase tudo (69,7 contra 70,6), e o tamanho pesa: bge-reranker afinado fica 3,7 atrás do reranker 4B; cada metade da base custa cerca de 4 pontos de R@10 (em grande parte pelo agente, que não temos).
- **Ganho esperado:** +5 a +12 em conjunto exato.
- **Custo:** 6–12 h de T4.
- **Já feito:** cascatas e saída antecipada são conhecidas (§2 do artigo: Soldaini & Moschitti 2020; Xin et al. 2020).
- **Experimento que mata (<1 h):** (a) recall de "todas as ouro no top 8" do MiniLM; se for baixo, a cascata limita o teto. (b) 0.6B sem treino, pontuando os 20 em 500 perguntas de desenvolvimento; se ficar muito abaixo do MiniLM treinado, testar só 200 perguntas de afinação antes de investir.
