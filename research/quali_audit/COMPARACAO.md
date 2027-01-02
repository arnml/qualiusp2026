# Duas auditorias do texto da qualificação (2027-01-02)

Pedido do autor: analisar como refazer o documento, com rigor de mestrado na USP. Feitas em separado, sem que uma visse a
outra, com o mesmo [roteiro](ROTEIRO.md), sobre o commit 855750a: [Codex](auditoria_codex.md) (`gpt-6.2-sol`, high; o
relatório se apresenta só como "GPT-6") e [Opus](auditoria_opus.md) (`claude-opus-5-6`). Nada em `quali/` foi alterado.

## Onde concordam

- Os números do texto batem quase sempre com os relatórios. O problema é que o texto parou no exp23.
- Graves: o título afirma uma habilidade relacional que os controles não demonstram; o exp22 aparece como sem resultado
  (foi rejeitado); o treino direto em posto baixo aparece como futuro (o exp32 já fez o posto 16, sem estabelecer a
  afirmação geral); faltam exp25 a 27, 31 a 34 e 37 a 39.
- Eixo proposto: diagnóstico sobre nomes de ponte e iscas; posto baixo como contribuição secundária.
- A "recuperação" de 86,8% não deve abrir o texto sem o comparador: ignorar a evidência recupera o mesmo.
- O exp39 entra como rejeitado, com a guarda e o quarto braço (sem marca).
- Falta conferência humana das iscas e dos negativos; os rótulos são de modelo.
- A aplicação com adaptador de posto 2 e roteador deve sair ou ser rebaixada.

## Onde diferem (conferido aqui na fonte)

| Ponto | Codex | Opus | O que a fonte mostra |
|---|---|---|---|
| Regulamento do mestrado | Res. CoPGr 7658/2019: 28 créditos, exame até 90 dias após a inscrição | FAQ do PPGEE: 70% dos créditos; não achou a resolução | A resolução é do PPGEE e diz 28 créditos; a FAQ diz 70%. As fontes oficiais divergem: **perguntar à secretaria** |
| MS MARCO | Ficha mistura dois artigos | Entrada publicada em workshop, correta | Codex: o CEUR lista 7 autores (Nguyen et al.); os 15 (Bajaj et al.) são do arXiv |
| Páginas de três artigos da ACL | Não apontou | Divergem do Crossref | A ACL Anthology confirma as da `bibli.bib`: nada a mudar |
| Linha do exp23 na tabela ("sem ganho nem no modelo completo") | Grave | Não apontou | Codex: o relatório diz "não estabelecido" (+3,8 [−4,2; 12,6]) |

## Onde diferem (decisão sua ou da orientação)

- **Dados de confirmação.** Opus: o MuSiQue não tem mais dados limpos suficientes; usar 2WikiMultiHopQA ou HotpotQA.
  Codex: as 431 questões reservadas podem servir para alguns contrastes, depois de um inventário de exposição.
- **Título.** Codex: "Bridge Names and Decoys in Iterative Evidence Selection for Multi-Hop Question Answering". Opus:
  "What Training with Earlier Evidence Teaches a Small Multi-Hop Evidence Selector".

## Só em um (não conferido aqui)

- Opus: a frase "o enxerto não superou a passada única" depende da métrica (grave). O exp31 mostra ganho em conjunto
  exato. O +5,2 / +11,5 que ele recalculou no exp14 é exploratório e não foi reproduzido.
- Opus: `graft.py` também muda *pooler* e cabeça; falta arquivo de revisão do exp33; contagem de "cerca de catorze"
  testes não fecha.
- Codex: descrições imprecisas de Noise-Gate, Ralev, GBR e Perlman em trabalhos relacionados; condições do truncamento
  único e da garantia gulosa nos fundamentos.

## Bibliografia

68 entradas citadas, conferidas pelos dois. Mudar: `bajaj2016msmarco` (escolher uma ficha íntegra);
`liu2026...` (PMLR v. 306 agora tem volume e páginas, segundo os dois); `yoon2026gbr` (o arXiv anuncia aceite na AAAI
2027; anais não conferidos). Restam preprints sem versão em anais localizada. Não conferidos: `gargiulo2025tsv` e
`golub2013matrix` em parte.

## Fases propostas

0. **Decisões (autor e orientação):** eixo e título; métrica principal; dados de confirmação; idioma do texto.
1. **Sincronizar os fatos** (não depende da fase 0): `EXPERIMENT_MAP`, `HYPOTHESES`, índice, erros factuais.
2. **Bibliografia:** correções acima e leitura dos trabalhos próximos (MECS, MAG, GBR, EGR).
3. **Método e definições.**
4. **Resultados**, no sumário novo.
5. **Plano e cronograma.**
6. **Introdução, trabalhos relacionados, título;** depois resumo e abstract.
7. **Conferência final** e compilação no Overleaf.
