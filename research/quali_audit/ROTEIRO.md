# Auditoria do texto da qualificação (mestrado, USP) e plano de reescrita

Repositório: C:\code\qualiusp2026. O texto é o de `quali/` (main.tex, chapters/, figures/, bibli.bib).
Escreva em português. Não edite nenhum arquivo do repositório. Não compile LaTeX. Não faça commit.

## Pedido do autor (palavras dele)
- "Podemos empezar a reescrever. [...] analisar como refazer nosso doc... importante é um testo de mestrado na USP. Deve ter rigor acadêmico!"
- "Importante no texto usar versões últimas e publicadas dos artigos na bib porque aí fica mais forte também"
- Auditar: qualidade, estrutura, correção, rigor e contradições. Fazer em fases.

## O que ler
1. `quali/` inteiro, `quali/EXPERIMENT_MAP.md`, `quali/RESEARCH_NOTES.md`, `quali/REVISION_LOG.md`.
2. `experiments/EXPERIMENTS.md`, `experiments/HYPOTHESES.md`, `AGENTS.md`, `research/ROADMAP.md`, e os relatórios dos
   experimentos que sustentam cada número que você conferir. O texto só pode afirmar o que os relatórios sustentam.
3. Experimentos recentes (exp36 a exp39), `research/iscas/`, `research/train_negatives/`, `research/tese_2027_01/`.
   O exp36 não foi rodado e não deve ser rodado.
4. Resultado do exp39, lido pelo plano registrado (`research/exp39_reading/`): ver EXP39.md, na mesma pasta deste arquivo.
5. Rascunhos em `drafts/` (mesma pasta deste arquivo). Foram feitos na nuvem por um modelo, antes de qualquer
   resultado do exp39. São material a conferir, não decisões. Aponte o que neles está errado ou ficou velho.

## Entregar (um relatório em Markdown)
1. **Correção**: cada número, citação atribuída ou afirmação factual do texto que não bate com a fonte, com
   arquivo:linha, o que o texto diz, o que a fonte diz. Diga o que conferiu e o que não conferiu.
2. **Contradições**: dentro do texto e entre o texto e os relatórios.
3. **Rigor**: afirmações mais fortes que a evidência, falta de controle estatístico, HARKing, termos não definidos,
   escolhas não justificadas, ameaças à validade ausentes, perguntas que a banca faria.
4. **Estrutura**: o que há, o que falta para uma qualificação de mestrado na USP, e o sumário proposto
   (capítulos e seções, o que cada um afirma, o que sai, o que vai para apêndice). Se citar norma ou regra da USP
   ou do programa, dê a fonte oficial; sem fonte, diga que é suposição.
5. **Qualidade**: escrita, figuras, tabelas, fluxo.
6. **Bibliografia**: para cada entrada citada, existe versão publicada (conferência ou periódico)? Confira na fonte
   oficial (ACL Anthology, OpenReview, PMLR, editora, DOI) e dê o link. Só preprint: versão mais nova, marcada como
   preprint. Não conferido: diga "não conferido". Nunca invente referência, ano, página ou venue.
7. **Plano de reescrita em fases**, com ordem, critério de pronto de cada fase e o que depende de decisão do autor
   ou do orientador.

Classifique cada achado como grave, médio ou menor. Comece o relatório com o nome exato do modelo que o escreveu.
