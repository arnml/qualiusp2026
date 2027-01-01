# Prova de conceito (CPU, exploratória)

Precisa de `numpy` e `scipy`. Dados: repositório público OSU-NLP-Group/HippoRAG, commit d5c8329, pasta
`reproduce/dataset/` (não copiados aqui). Todos os scripts recebem os mesmos dois argumentos:

    python3 -I -B <script> <HippoRAG reproduce/dataset> <clone deste repositório>

| Script | O que testa |
|---|---|
| `lexical_esl.py`, `tree_crf.py`, `chain_baselines.py` | modelos de conjunto só com sinais de palavras |
| `neural_stack.py` | notas reais de uma passada mais ligações, contra o iterativo |
| `neural_checks.py` | tentativas de derrubar o resultado acima |
| `decoys.py` | perguntas com e sem isca |
| `egr.py` | a receita publicada mais próxima (EGR) |
| `route.py` | iterar só quando há dúvida |

`banca/` e `curtos/` guardam checagens extras das revisões.

As saídas (`.json`, `.npz`) não estão no commit: os scripts as recriam. `claims.py`, `power.py`, `checks.py` e
`times.py` (pasta `analise_resultados_salvos/`) também recriam os seus `.json`.
