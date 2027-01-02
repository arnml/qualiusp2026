# Ficha 01 — Are We Done with Multi-Hop RAG?

## 1. Identificação
- **Título:** Are We Done with Multi-Hop RAG? An Evidence-Ladder Audit of Five QA Benchmarks
- **Autores:** Anjishnu Kumar, Rahul Atul Bhope, Piyush Behre, Omar Zia Khan, Ankur Gupta (Microsoft)
- **Ano/venue:** arXiv 2612.35738, v1 de 21/12/2026 (cs.IR, cs.CL, cs.AI). A página do arXiv informa ECIR 2027; não conferi no site da conferência.
- **Link:** https://arxiv.org/abs/2612.35738 · HTML: https://arxiv.org/html/2612.35738v1

## 2. O que foi lido e como
- Texto completo do HTML v1 (§1–§8, Tabelas 1–7, referências, Apêndice A), por extração de texto numa aba própria, já fechada.
- **Não lido:** o conteúdo gráfico das Figuras 1–4 (só as legendas). Na Figura 3, só uso os números escritos no texto.
- **Código:** o artigo diz que agregados, código, prompts e pré-registros "serão" liberados. Uma busca não achou repositório. Não há código conferido.
- Fora do artigo, para a seção 8: HTML do Beam Retrieval (2308.08973v2) e resumo do GBR (2612.06892), ambos lidos só por um extrator automático (WebFetch), não na íntegra.

## 3. Método
É uma auditoria, sem método novo de treino. **Nada é treinado**: não há positivos, negativos nem perdas.

- **Entrada:** 5 coortes de 1.000 perguntas e os corpora do HippoRAG 2 (MuSiQue: 11.656 passagens). É recuperação em corpus aberto, **não** o pool fechado de 20.
- **Escada de evidências** (leitor fixo, no máximo 5 passagens):
  - L0: sem passagens.
  - L1: top-5 denso (NV-Embed-v2).
  - L2: top-5 do HippoRAG 2 reproduzido.
  - L3 ("XP"): top-20 do HippoRAG 2 + até 15 passagens achadas por consultas escritas por LLM (denso + BM25 com RRF); o Qwen3.6-27B escolhe **exatamente 5** numa única comparação em lista.
  - L4: só as passagens ouro.
  - Controles: B5 (BM25 top-5) e D10 (denso top-10).
- **Leitores:** Qwen3.6-27B e Phi-4 14B, 4 bits, guloso.
- **Métricas:** F1 de tokens da *resposta*, estrito e "verificado" (um erro estrito vira acerto se os dois juízes LLM, os próprios leitores, concordam). Auditoria de referências sem ver saídas de sistema (remove 98 das 1.000 do MuSiQue). IC 95% por bootstrap pareado.
- **Custo:** não reportado (sem tempo, GPU ou latência), embora o resumo peça que comparações pesem custo.

## 4. Contribuição e resultados

### MuSiQue, F1 da resposta, todas as 1.000 perguntas (Tabela 2)
| Leitor | Métrica | L0 | L1 | L2 | L3 | L4 |
|---|---|---|---|---|---|---|
| Qwen | estrito | 16,4 | 47,1 | 52,1 | 63,9 | 79,2 |
| Qwen | verificado | 18,9 | 52,6 | 58,1 | 70,6 | 86,1 |
| Phi-4 | estrito | — | 35,3 | — | 48,6 | 63,4 |
| Phi-4 | verificado | — | 47,5 | — | 63,3 | 79,0 |

### Ganhos auditados, F1 verificado, Qwen / Phi-4 (Tabela 3)
| Base | L3−L1 | L4−L3 |
|---|---|---|
| MuSiQue (n=902) | +18,9 / +16,1 | +15,0 / +16,9 |
| 2Wiki | +17,0 / +16,6 | +5,2 / +5,4 |
| HotpotQA | +3,5 / +3,2 | +3,1 / +5,0 |
| NQ | +1,2 / −0,5 | +6,6 / +7,8 |
| PopQA | +1,7 / +0,7 | +5,8 / +4,4 |

### MuSiQue por número de passagens ouro "não nomeadas" (título ausente da pergunta; Tabela 5, Qwen)
| Não nomeadas | n | L3−L1 | L4−L3 |
|---|---|---|---|
| 0 | 16 | +3,1 [0,0; 9,4] | +3,1 |
| 1 | 295 | +23,5 | +8,0 |
| ≥2 | 689 | +15,9 | +19,1 |

### Outros números do MuSiQue
- **4 saltos** (17% das perguntas): L4−L3 = 40,1 e L3−L1 cai a 9,5. Concentram 38% da perda não atribuída a ruído (§5.2).
- **Saltos do meio:** recall no top-20 do HippoRAG 2 é 12,3 pontos menor que nas pontas [8,5; 16,3] (exploratório). O 1º salto é nomeado em ~metade das perguntas; os posteriores, em 3–14%.
- **Cadeia completa** ≈ produto dos recalls por salto (dentro de 2,7 pontos): as falhas se acumulam.
- **Seleção** (§5.4): em 17% das perguntas a evidência completa está no pool de 35, mas fora das 5 escolhidas. Trocar pelas ouro, contra troca placebo, dá +11,6 F1 [6,4; 17,1], só 6–19% da perda sem ruído.
- **Alocação da perda** (F1 estrito, Qwen): recuperação responde por 6,3 dos 36,1 pontos perdidos (5,3 com placebo).
- **Distratores:** trocar as não ouro por passagens sem relação, quando as ouro já estão nas 5, sobe F1 em 2,7 (Qwen) e 5,0 (Phi-4). É agregado nas 5 bases (n=4.285).
- **Embedder domina:** NV-Embed-v2 dá +17,1 de recall@5 denso sobre e5-large-v2; o HippoRAG 2 soma só 3,0–3,5.
- **Recuperação** (Tabela 1, recall@5): denso 69,3; HippoRAG 2 reimplementado 72,0. O texto do §4 cita 72,4 para a execução com o código oficial.

### Geral
HotpotQA, NQ e PopQA estão saturadas quanto à recuperação; MuSiQue e 2Wiki não. Diferenças publicadas de 1–2 F1 ficam abaixo do efeito mínimo detectável com n=1.000 (MuSiQue: 3,8 F1).

**Conjunto exato e recall do L3 não são reportados.** O k entregue é fixo (5), não o número real de apoios.

## 5. Análise dos autores
- **Ganho:** só aparece quando há evidência não nomeada que o denso perde. Perguntas que nomeiam tudo não mostram ganho detectável.
- **Não nomeada ≠ inalcançável:** o teste pré-declarado de dose-resposta só valeu em parte (agregado: 0,5 → 17,8 → 11,8). No HotpotQA, o denso acha as não nomeadas mesmo assim.
- **Falha:** com 2 ou mais não nomeadas, o próprio melhor pipeline falha. Hipótese para os saltos do meio: não têm a pista do nome (1º) nem da relação pedida (último).
- **Perda residual:** forma da resposta, referências duvidosas e ambiguidade explicam a maior parte; perguntas que todos os degraus erram são sobretudo problema de medição.
- **Ablações:** não há ablação interna do XP (expansão de consultas vs. seletor em lista). Não se sabe quanto vale cada peça. Há só os controles B5 e D10; o D10 fecha 26–37% da lacuna, e o XP ainda ganha +11,9 do D10 no MuSiQue.

## 6. Limitações e trabalhos futuros dos autores
**Limitações (§7):**
- Uma coorte por base, corpora de 6–12 mil; em escala web os regimes podem mudar.
- Leitores de 4 bits que também são juízes; nenhum juiz de terceira família nas 13.175 falhas (calibração com n=150).
- L3 desenvolvido no MuSiQue, então o ganho ali pode ser otimista.
- **Recuperadores iterativos (IRCoT) não testados.**
- "Nomeada" é um proxy lexical por título.
- Limiares de regime e análise de deslocamento são post hoc ao leitor 1.

**O que sugerem que falta.** Não há seção de trabalhos futuros. As sugestões estão em:
- §6, recomendações: (1) "ladder card"; (2) estratificar por evidência não nomeada e desenhar benchmarks por **número e posição** de saltos não nomeados; (3) não comparar leitores com F1 estrito; (4) dimensionar o teste e reportar MDE; (5) auditar referências sem ver respostas de sistemas; (6) validar o teto ouro; (7) aposentar HotpotQA/NQ/PopQA como benchmarks de recuperação e avaliá-la em conjuntos composicionais profundos como o MuSiQue.
- §8: benchmarks da próxima geração devem controlar o que a pergunta deixa sem dizer.
- §5.1: no MuSiQue a folga "ainda está na recuperação".
- §5.4: o restante da perda está no uso da evidência pelo leitor e nos rótulos.

**Nenhum método é proposto** para fechar a lacuna.

## 7. Crítica nossa
- **"Folga na recuperação" está superdimensionada (nossa).** L4−L3 = 15,0 mistura recuperar, selecionar e **remover distratores** (L3 sempre entrega 5; L4 entrega 2–4). A troca por ouro atribui à recuperação só 5,3–6,3 pontos, em F1 *estrito*, não diretamente subtraível dos 15,0 *verificados*. Ainda assim, sugere que entregar o conjunto do tamanho certo pode valer tanto quanto achar o que falta. O artigo não isola esse efeito.
- **Seleção (conta nossa):** 17% × 11,6 ≈ 2 F1 no total do MuSiQue, supondo que os 11,6 são a média nessas perguntas. É o que um seletor perfeito de 5 ganharia sobre o LLM de 27B naquele pool.
- **"Pipeline mais forte" sem concorrente treinado:** faltam IRCoT, Beam Retrieval e seletores de conjunto (SetR). A lacuna L4−L3 pode ser bem menor com eles.
- **Sem recall@5 nem cadeia completa do L3**, embora a tese seja sobre recuperação. Não dá para separar expansão de seleção.
- **Tabelas por salto incompletas:** 2, 3 e 4 saltos não têm tabela própria; a posição do salto é medida no HippoRAG 2, não no L3.
- **Comparabilidade com o nosso: nenhuma direta.** Corpus aberto, F1 de resposta, LLMs de 14–27B, k=5 fixo, 1.000 perguntas do pacote HippoRAG 2. Nosso: pool fechado de ~20, conjunto exato, 22,7M. Transferem-se só os **diagnósticos** (não nomeadas, 4 saltos, saltos do meio, custo de distratores).
- **Para a qualificação:** o artigo apoia usar o MuSiQue (um dos dois conjuntos ainda sensíveis) e sugere estratificar nossos resultados por passagens não nomeadas e por saltos.

## 8. O que modificar para aumentar o ganho
Os ganhos são **palpites**. Os tempos de T4 são estimativas grosseiras, não medidas.

Referência externa importante: no pool fechado de 20 do MuSiQue-Ans (dev), o **Beam Retrieval** (NAACL 2024, DeBERTa-large, número de saltos previsto) reporta Retrieval EM (conjunto exato) **77,4 com feixe 1 e 79,3 com feixe 2**, contra 53,5 do Ex(SA) ([2308.08973](https://arxiv.org/html/2308.08973v2), Tabela 3). O teto prático está muito acima de um modelo de 1.000 perguntas, se o nosso conjunto exato global for parecido com os ~39% do estrato de iscas (o roteiro não dá o global).

### P1. Treinar no MuSiQue-Ans train inteiro, com todos os não apoios
- **Muda:** de 1.000 para ~20 mil perguntas (19.938, de memória: conferir); mesmo MiniLM, todos os negativos.
- **Por quê:** nosso +5,4 só com 2,5x mais pares. O Beam Retrieval chega a ~77–79 com encoder grande e treino longo. O artigo não trata disso.
- **Ganho (palpite):** +8 a +20 pontos de conjunto exato. É a única das três com chance clara de ganho forte.
- **Custo (palpite):** ~1–3 h por modelo no pontua-tudo; 3–8 h no iterativo.
- **Já feito:** treinar no conjunto completo é o padrão (Beam Retrieval). **Não é novidade**; serve de base mais forte sobre a qual medir o método. Se o limite de 1.000 perguntas for parte deliberada da pergunta de pesquisa, esta proposta muda o escopo.
- **Teste que mata:** curva 1k → 4k. Se 4k não der ≥ +3, o limite é o modelo, não os dados.

### P2. Decidir o conjunto inteiro (feixe de cadeias + pontuação e tamanho do conjunto)
- **Muda:** manter B cadeias no iterativo e repontuar cada conjunto candidato (2, 3 ou 4) em conjunto, em vez de parar de forma gulosa por passagem.
- **Por quê:** falhas se acumulam por salto (produto dos recalls); 4 saltos têm L4−L3 = 40,1; distratores custam 2,7–5,0 F1.
- **Ganho (palpite):** +2 a +5. Cautela: no Beam Retrieval, feixe 1 → 2 vale só **+1,9** EM; o grosso teria de vir do tamanho e do conjunto, não do feixe.
- **Custo:** inferência com feixe ≈ 0; cabeça de conjunto, 2–4 h.
- **Já feito:** [Beam Retrieval](https://arxiv.org/html/2308.08973v2) (feixe), [SetR](https://aclanthology.org/2025.acl-long.861) (seleção de conjunto com LLM; visto só em resultado de busca). A combinação num cross-encoder pequeno não foi procurada a fundo.
- **Teste que mata (0 h de treino):** nas predições atuais, medir (a) conjunto exato com k oráculo vs. k previsto e (b) quantas vezes o conjunto ouro está entre os B melhores feixes. Se ambos derem < 3 pontos de folga, abandonar.

### P3. Supervisão por salto, mirando pontes e saltos do meio
- **Muda:** usar a decomposição do MuSiQue para dar ordem aos alvos do iterativo, condicionar na entidade-ponte da passagem já escolhida e dar mais peso a exemplos de 3–4 saltos e do salto do meio.
- **Por quê:** salto do meio −12,3 de recall; 689/1.000 perguntas têm ≥2 não nomeadas. Liga com nosso resultado das iscas (o nome-ponte repetido atrapalha o iterativo).
- **Ganho (palpite):** +1 a +4, concentrado em 3–4 saltos. Nossa tentativa de mexer nos negativos (iscas) deu −1,4, o que recomenda prudência.
- **Custo:** 2–4 h.
- **Já feito:** o [GBR](https://arxiv.org/abs/2612.06892) (preprint, 12/2026) ataca a "ponte invisível à pergunta" sem treino, com LLM e índice de entidades, e reporta recall@5, não conjunto exato. Vale uma ficha própria. Não procurei trabalhos sobre ordem ou pesos por salto.
- **Teste que mata (0 h):** medir nosso recall por posição do salto nas predições atuais. Se o salto do meio não for claramente pior no pool de 20, abandonar a ênfase nele.

### Ordem sugerida
1. Os dois testes sem treino (P2 e P3) e a estratificação por não nomeadas/saltos.
2. A curva de aprendizado da P1.
3. Só então escolher o método.
