# Amostra de 50 iscas

Para conferir à mão se algumas "iscas" do exp38 são, na verdade, evidência válida.

- `amostra.json`: 50 pares (pergunta, passagem), na ordem sorteada.
- `exportar.py`: gera `textos.json`.
- `textos.json`: pergunta, passos, ponte, passagens de evidência e a isca.

Os textos vêm do MuSiQue (Trivedi et al., 2022, arXiv 2108.00573), licença CC BY 4.0. Arquivo de treino com sha256
`83a75b1e11e4e9bb8f8308e72ac40ca617ae4431b3a0d955b61cab259248490a`.

    python -I exportar.py amostra.json ../../experiments/exp38_decoy_names/results/design.json <musique_ans_v1.0_train.jsonl> textos.json
