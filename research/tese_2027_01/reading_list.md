# Thesis reading list: the papers we use

_Updated 2027-01-01. Same text as the study Doc; photos and page snapshots are left out._

**How to read this.** Start with the six must-reads marked ★, in number order (★1 to ★6). The rest is grouped by the question it answers, older and newer work side by side, and each group opens with why it is there. Full cards have the details; short entries are for when you want more.

Our question: how much of the gain of an iterative evidence selector comes from just following names from one passage to the next, and can a method of ours do better on passages that only repeat the name.

**What changes for us.** MAG already showed, for a large language model judge, that hiding the bridge name removes most of the gain from conditioning. So “the gain comes from names” is not ours to claim as new. MECS (CIKM 2026) already trains a selector that rereads what it picked and shows on MuSiQue that taking that text away costs it, so “picking with the earlier picks in view helps” is not ours either. What I did not find: a test of whether decoys that repeat the name mislead such a selector, scored on the exact set against a one-pass twin, and training that makes it resist them. CED-RAG and SCES-RAG could also be close and were not read beyond an abstract or a search result.

Cards and most short entries say how much of the paper was actually read; where one does not, treat it as not checked closely:

- **Read directly:** the page text itself, in the parts named.
- **Full text, by tool:** the whole text went through a tool that summarizes it. This is not a line-by-line reading, so check every number in the PDF before you cite it.
- **Partial, abstract only, not opened:** exactly that.

“Read in parts” means a tool that summarizes pages, so check each number in the PDF before you cite it. The search, last widened on 1 January 2027, is not complete: citation databases and arXiv’s own search were partly out of reach.

## Short glossary

| Term | Meaning here |
| --- | --- |
| Multi-hop | a question that needs two or more passages, one leading to the next |
| Bridge entity | the name found in one passage that you need to find the next |
| Evidence selector | a model that picks which passages support the answer |
| One shot / iterative | score all passages once / pick one, reread the question with it, pick again |
| Exact set | correct only if the picked passages are exactly the right ones |
| Decoy | a wrong passage that also contains the bridge name |
| Bias-only model | a model that sees only the shortcut |
| Ablation | turning one part off to see what it was worth |

## 1. The task, and how to measure it

*Why: before any method, know what a question looks like, how it can be solved by a shortcut, and how big a difference you need to see.*

### ★1 MuSiQue: Multihop Questions via Single-hop Question Composition (2021)

- **Authors:** Harsh Trivedi, Niranjan Balasubramanian, Tushar Khot, Ashish Sabharwal
- **Where:** Stony Brook University; Allen Institute for AI
- **Context:** many “multi-hop” datasets could be solved by shortcuts, without connecting two facts.
- **Contribution:** builds 2 to 4 hop questions by chaining single-hop questions where each step needs the previous answer. This is our dataset.
- **Limitations:** the authors say the connectedness filter is applied only to the first question, and the filters use transformers. Our own reading: nothing stops the next passage from repeating the bridge name.
- **Why it matters to us:** that repeated name is exactly the shortcut we study.
- **Look for:** how distractor passages are retrieved without the intermediate answers.
- **Read:** full text, by tool (figures not seen). [arXiv](https://arxiv.org/abs/2108.00573)

### Shorter: data and measurement

- **Are We Done with Multi-Hop RAG?** (2026, preprint; its note says ECIR 2027): gains from better retrieval sit in questions that do not name their evidence; small gaps need thousands of questions. **For us:** split results by whether the bridge is named. [arXiv](https://arxiv.org/abs/2612.35738), read in parts.
- **FondueQA** (2026, preprint): 20 passages, 2 to 4 facts, competing entities; a possible second test set (release not checked). [arXiv](https://arxiv.org/abs/2611.09274), read in parts.

## 2. How selectors pick passages

*Why: these are the methods we build on and compare with, some picking step by step and some all at once.*

### ★2 End-to-End Beam Retrieval for Multi-Hop Question Answering (2023)

- **Authors:** Jiahao Zhang, Haiyang Zhang, Dongmei Zhang, Yong Liu, Shen Huang
- **Where:** Beijing University of Posts and Telecommunications; Tencent Research
- **Context:** picking evidence one step at a time can fail early and never recover.
- **Contribution:** trains the selector over all steps and keeps several chains alive. On MuSiQue it reports 79.31 exact evidence match with a large model.
- **Limitations:** training cost grows with the beam; weak on its own in open-domain search.
- **Why it matters to us:** it is the iterative selector we compare against, at our small size.
- **Look for:** what the model reads at each step, and that a beam of 3 or 4 does worse.
- **Read:** full text, by tool. [arXiv](https://arxiv.org/abs/2308.08973)

**Do later papers say it relies on surface hints?** I found none that does. I screened the titles of 119 citing works and opened only a few, so I could have missed one. Neither the authors nor the critics tested it by hiding or swapping names.

- **GRITHopper (EACL 2026):** reports that Beam Retrieval “degrades substantially under out-of-distribution evaluation” and tends to stop too early. It blames overfitting, not word overlap. With the usual 20 passages Beam Retrieval does well, but outside its training setting its first pick on MuSiQue falls from 88.75 at step 1 to 12.84 at step 4 ([EACL version](https://aclanthology.org/2026.eacl-long.5)). [arXiv](https://arxiv.org/abs/2503.07519), read in parts, by tool.
- **Dua et al. (2021):** about a different HotpotQA selector: it “exploits lexical cues like ‘founded’ in the second passage”. [ACL Anthology](https://aclanthology.org/2021.emnlp-main.561/), read in parts, by tool.
- **ChainCheck (2026):** for evidence scorers on HotpotQA, matching the bridge name or title alone reaches the top score on its chain test. [arXiv](https://arxiv.org/abs/2611.11965), read in parts, by tool.
- **Against the idea:** Sidiropoulos et al. (2021) report that dense retrievers, including an iterative one, often fail to capture exact word overlap. So “only word matching” is too strong as a general claim. [arXiv](https://arxiv.org/abs/2106.08433), read in parts, by tool.

### S²LMR: Supervised Sequential Long-Context Multi-Step Retriever (2026)

- **Authors:** Qiang Hu, Kaiyi Ji
- **Where:** University at Buffalo
- **Context:** simple supervised step-by-step selectors lag behind.
- **Contribution:** fixes the gap between training and use (harder negatives, noisy earlier picks, position) and gets close to the best, with about 2 hours of training.
- **Limitations:** no limitations section; no results by number of hops; no released code that we found.
- **Why it matters to us:** the nearest neighbor in cost, and the paper that started our low-rank idea.
- **Look for:** where its negative examples come from.
- **Read:** full text, by tool. [arXiv](https://arxiv.org/abs/2611.28995)

### Shorter: other selectors

- **Recurrent retrieval over reasoning paths** (2019): “encode once, then pick step by step” is old. [arXiv](https://arxiv.org/abs/1911.10470)
- **Select, Answer and Explain** (2019): attention between documents, a baseline we still owe. [arXiv](https://arxiv.org/abs/1911.00484)
- **Adaptive-k** (EMNLP 2025): choose how many passages by the largest drop in score; the simplest answer to “what if k is not given?”. [PDF](https://aclanthology.org/2025.emnlp-main.1017.pdf), read in parts.
- **Q-RAG** (ICLR 2026): trained on HotpotQA, Beam Retriever’s exact match on MuSiQue is 0.36; it is also told how many passages to pick, as ours are. [PDF](https://proceedings.iclr.cc/paper_files/paper/2026/file/372dee09e0c3c17df69d990b4735adac-Paper-Conference.pdf), read in parts.
- **Query-focused reranker** (EMNLP 2026): one pass that reads all candidates together beats a one-by-one reranker on MuSiQue. **For us:** a committee may say the gain comes from seeing passages together. [PDF](https://aclanthology.org/2026.emnlp-main.1607.pdf), read in parts.
- **Recursive Dense Retrieval** (2026, preprint): trains on wrong earlier picks so that it can recover. A rival recipe against decoys. [arXiv](https://arxiv.org/pdf/2612.18472), read in parts.
- **MAGNET** (2026, preprint): conditioning on earlier clues improves the order of passages but not coverage. [arXiv](https://arxiv.org/abs/2612.16618), read in parts.

## 3. Shortcuts and hints: what is already known

*Why: our question is how much of the gain is just following a name, so read what others have already shown.*

### ★3 Reranking Misses the Bridge: Grounded-Bridge Reranking (2026)

- **Authors:** Jeewoo Yoon, Seong Choi, Jinyoung Han
- **Where:** Raondata; Sungkyunkwan University
- **Context:** rerankers drop the later passage because it talks about a “bridge” entity that the question never names.
- **Contribution:** one language model call writes the chain, and the entity brings the passage back. Giving the right bridge lifts last-step accuracy on MuSiQue from 54.2% to 74.6%; a control entity gives 51.3%.
- **Limitations:** one encoder and one reader; cannot handle bridges without a proper name.
- **Why it matters to us:** its “wrong entity” control is the design we copied for exp37.
- **Look for:** how the control entity is matched to the true one.
- **Read:** full text, by tool. [arXiv](https://arxiv.org/abs/2612.06892)

### ★4 MAG: Unifying Retrieval, Reranking, and Search Planning through Shared Parameters (2026)

- **Authors:** Dongxu Yang, Yuyu Luo, Youmin Chen, Ying Zhao, Xiaojian Liao
- **Where:** affiliation not shown in the parts I read
- **Context:** search agents use separate models to retrieve, rerank and plan; the agent’s current query often names the entity that leads to the next passage.
- **Contribution:** one 4B model does all three at different depths. What matters to us: on 1,320 later-hop MuSiQue searches with the same candidates, the question alone scores 42.7, question plus query 54.0, and the same query with the bridge name hidden 43.5 (recall of the top 10, 12-layer judge).
- **Limitations:** a preprint; the name sits in a query written by a model, not in passages; decoys that repeat the name are not scored apart; name edits are not reported by number of hops.
- **Why it matters to us:** it already shows that much of the gain comes from names. Cite it, and do not claim that point as ours.
- **Look for:** the hiding test (section 4.2, Figure 4) and the edits in appendix F.
- **Read:** parts, by tool and browser; some appendices not seen. [arXiv](https://arxiv.org/html/2612.37124), 22 December 2026.

### Compositional Questions Do Not Necessitate Multi-hop Reasoning (2019)

- **Authors:** Sewon Min, Eric Wallace, Sameer Singh, Matt Gardner, Hannaneh Hajishirzi, Luke Zettlemoyer
- **Where:** University of Washington; Allen Institute for AI; University of California, Irvine
- **Context:** HotpotQA was treated as a test of multi-hop reasoning.
- **Contribution:** a model that reads one paragraph at a time still scores 67 F1. Stronger distractors lower it, but retraining recovers much of the loss.
- **Limitations (our reading):** about HotpotQA and reading comprehension, not evidence selection.
- **Why it matters to us:** harder distractors alone do not force reasoning. A committee may ask this.
- **Look for:** the adversarial distractor experiment.
- **Read:** full text, by tool. [ACL Anthology](https://aclanthology.org/P19-1416/)

### Is Multihop QA in DiRe Condition? (2020)

- **Authors:** Harsh Trivedi, Niranjan Balasubramanian, Tushar Khot, Ashish Sabharwal
- **Where:** Stony Brook University; Allen Institute for AI
- **Context:** a correct answer does not show that the model connected the facts.
- **Contribution:** a probe that measures “disconnected reasoning”, and a dataset change that reduces it.
- **Limitations:** assumes facts have no order; behavior on partial contexts may differ from full ones; it does not check how facts are combined.
- **Why it matters to us:** it gives a test we can borrow: remove one piece of evidence and see if the model notices.
- **Look for:** the sufficiency test.
- **Read:** sections 1 to 6 and appendices, by tool (results table not readable). [arXiv](https://arxiv.org/abs/2005.00789)

### Shorter: how models take shortcuts and match words

- **Foundations of shortcut learning** (2023): an easy feature can beat a reliable one. [arXiv](https://arxiv.org/abs/2310.16228)
- **Pathway to Relevance** (EMNLP 2025): a MiniLM cross-encoder matches terms, partly by meaning, much like BM25. So “only repeated words” is too strong. [PDF](https://aclanthology.org/2025.emnlp-main.1297.pdf), read in parts.
- **How BERT cross-encoders model relevance** (2026, preprint): word matching first, then meaning; some parts of a large model are fooled by hard negatives. [arXiv](https://arxiv.org/pdf/2610.41425), read in parts.

## 4. Closest to our method: links and choosing a set

*Why: check these before saying that anything of ours is new.*

### ★5 Evidence Graph Reranking, EGR (2026)

- **Authors:** Angshul Majumdar
- **Where:** Indraprastha Institute of Information Technology Delhi (IIIT-Delhi), New Delhi
- **Context:** ranking passages one by one misses passages that only make sense together.
- **Contribution:** no training: a small reranker’s score plus a bonus when a passage already chosen mentions this passage’s title. On 300 MuSiQue questions it goes from 19.33 to 27.00 (all evidence in 3 passages; 95% CI of the gain 3.33 to 12.00).
- **Limitations:** needs explicit title mentions; does not measure answers or robustness to misleading links; no comparison with diversity selection (MMR), stronger rerankers or a trained step-by-step selector; its three weights were fixed in earlier development.
- **Why it matters to us:** it is the closest work. “One pass plus links helps” is not our novelty.
- **Look for:** the formula, and which comparisons are missing.
- **Read:** full text of the PDF, by tool (12 pages), and the author’s [code repository](https://github.com/AngshulMajumdar/Evidence-Graph-Reranker).

### ★6 MECS: State-Conditioned Evidence Coalition Selection for Multi-Hop Retrieval-Augmented Question Answering (2026)

- **Authors:** Xingnan Jin, Yongping Du, Mingyang Li, Binrui Wang
- **Where:** Beijing University of Technology
- **Context:** rerankers score each passage once against the question, but what a passage is worth depends on what was already picked.
- **Contribution:** a step-by-step selector (bge-large) that scores each remaining passage given the picked ones, with signals for bridges and contradictions. On MuSiQue all supporting passages are among its 4 picks in 95.26% of questions, against 81.83% for the best rival. Without the picked text in its input this falls to about 89% (read from their Figure 2).
- **Limitations (our reading):** always 4 picks, so not the exact set; no name swaps and no decoys scored apart; one training seed; state and passage are encoded separately; no code link seen in the paper.
- **Why it matters to us:** it is the closest method. “Picking with the earlier picks in view helps” is published; the name question is not tested.
- **Look for:** how it picks its wrong passages for training (appendix A): ranked by shared words, which with MuSiQue’s 20 passages means, I infer, almost all of them.
- **Read:** full text of the PDF, by tool; the main results and ablation pages also seen as images. [ACM](https://dl.acm.org/doi/10.1145/3799682.3840801), CC BY 4.0.

### Seen only as abstracts or search results

- **CED-RAG** (CBASE 2026): a DeBERTa cross-encoder ranks passages that complement a first pick, on MuSiQue. **Limit:** two picks; no name control in the abstract. [DOI](https://doi.org/10.1109/cbase71970.2026.11797463), abstract only.
- **SCES-RAG** (Springer chapter): “Semantic Evidence Selection for Multi-hop QA”. Known only from a search result. [ACM](https://dl.acm.org/doi/10.1007/978-981-92-3426-4_8), not opened.

### Title Anchors Help, Tested Co-occurrence Edges Do Not (2026)

- **Authors:** Yawar Azad
- **Where:** Government College of Engineering and Technology, Jammu, India
- **Context:** many systems build entity graphs; it is unclear which links help.
- **Contribution:** turns each link type on and off. Title links help, entity to entity links do not; on news text the graph hurts.
- **Limitations:** needs titles that are entity names; corpus built only from question paragraphs.
- **Why it matters to us:** the best example of how to ablate links, which our method needs.
- **Look for:** the plan fixed before the test.
- **Read:** almost all, directly. [arXiv](https://arxiv.org/abs/2612.36692)

### Shorter: following names and links

- **HopRetriever** (2020): the text around a link carries signal. [arXiv](https://arxiv.org/abs/2012.15534)
- **HippoRAG 2** (ICML 2025): on MuSiQue, linking by entity name alone does worse (53.8) than plain dense search (69.7). [PMLR](https://proceedings.mlr.press/v267/gutierrez25a.html), read in parts.
- **REGLAR** (2026, preprint): following names with no training almost suffices on 2WikiMultiHopQA (gold recall 98.6) and does little on MuSiQue (57.7). [arXiv](https://arxiv.org/abs/2612.37322), read in parts.

## 5. Decoys and robustness: same name, wrong fact

*Why: this is where we expect an iterative selector to fail, and where a method of ours would have to do better.*

- **Collapse of Dense Retrievers** (ACL 2025): literal word match and a repeated entity can outrank the passage with the fact. [ACL Anthology](https://aclanthology.org/2025.acl-long.447), read in parts.
- **Rerankers are fooled by lexical similarities** (FEVER workshop 2025): rerankers do badly when the right passage shares few words. Its split by word advantage is easy to copy. [ACL Anthology](https://aclanthology.org/2025.fever-1.2), read in parts.
- **RELEVER** (2026, preprint): passages that mention the right entities but do not state the relation fool retrievers; MiniLM reranking finds 0.232 precision. **Limit:** one relation per query, not multi-hop. [arXiv](https://arxiv.org/html/2612.19826), read in parts.
- **Entity-Collision** (2026, preprint): every distractor shares the answer’s entity words; shows how to report results by number of decoys. **Limit:** one hop, synthetic. [arXiv](https://arxiv.org/pdf/2605.29630), read in parts.
- **When Direction Matters** (2026, preprint): same entities, reversed relation; rerankers still fail often, and small models learn it worse. **For us:** a warning for a MiniLM method. [arXiv](https://arxiv.org/html/2611.15417v1), read in parts.
- **Verification Without Sufficiency** (2026, preprint): on MuSiQue, judging a later passage against the question alone is near chance (0.546); against the right sub-question it is 0.840. [arXiv](https://arxiv.org/html/2608.00585v1), read in parts.
- **CRiT-QA** (LREC 2026): MuSiQue with false chains that branch off at each hop. **Limit:** tests answering models, not selection. [PDF](https://aclanthology.org/2026.lrec-1.410.pdf), read in parts.

## 6. Training a model not to lean on a shortcut

*Why: if decoys do hurt, these are the tools for our method.*

### Don’t Take the Easy Way Out: debiasing with ensembles (2019)

- **Authors:** Christopher Clark, Mark Yatskar, Luke Zettlemoyer
- **Where:** University of Washington; Allen Institute for AI
- **Context:** models learn dataset shortcuts and fail outside the training data.
- **Contribution:** first train a model that only sees the shortcut, then train the main model together with it, so the main model learns the rest. At test, keep only the main model.
- **Limitations:** the shortcut must be known in advance; it costs accuracy inside the training domain; one weight was tuned on the test set.
- **Why it matters to us:** our proposed method comes from this idea, with name links as the shortcut model.
- **Look for:** the product formula and the “learned mixin”.
- **Read:** full text, by tool. [arXiv](https://arxiv.org/abs/1909.03683)

### Unlearn Dataset Bias by Fitting the Residual, DRiFt (2019)

- **Authors:** He He, Sheng Zha, Haohan Wang
- **Where:** Amazon Web Services; New York University; Carnegie Mellon University
- **Context:** same problem as Clark, in natural language inference.
- **Contribution:** the same math told as fitting what the biased model cannot explain.
- **Limitations:** needs prior knowledge of the bias; if the bias explains everything, there is nothing left to learn from; a too strong bias model removes useful information.
- **Why it matters to us:** its second limitation is our main risk, because the bridge name is mostly a correct clue.
- **Look for:** the training in two steps.
- **Read:** sections 1 to 4.4 and the appendix, by tool, from two sources. [arXiv](https://arxiv.org/abs/1908.10763)

### Why Overparameterization Exacerbates Spurious Correlations (2020)

- **Authors:** Shiori Sagawa, Aditi Raghunathan, Pang Wei Koh, Percy Liang
- **Where:** Stanford University
- **Context:** larger models can be worse on the rare cases where the shortcut is wrong.
- **Contribution:** upweighting those rare cases does not help such models; removing part of the common cases does.
- **Limitations:** simplified synthetic settings and a linear analysis; subsampling throws data away.
- **Why it matters to us:** training uses only 6 random wrong passages per step, so first check whether our models fail on decoys they never trained on.
- **Look for:** the difference between memorizing rare cases and learning them.
- **Read:** parts only. [PDF](https://proceedings.mlr.press/v119/sagawa20a/sagawa20a.pdf)

### Shorter: other training fixes

- **Avoiding Reasoning Shortcuts** (2019): adversarial training helps only partly. [arXiv](https://arxiv.org/abs/1906.07132)
- **Debiasing makes bias more accessible** (2021): debiasing does not erase the shortcut from the model. [arXiv](https://arxiv.org/abs/2109.04095)
- **Entity bias in relation extraction** (ACL 2025, short): train against names, test by swapping them; the gains are small. [PDF](https://aclanthology.org/2025.acl-short.53.pdf), read in parts.
- **InterpoLated Learning** (ACL 2025): a newer way to train away shortcuts than the 2019 methods; not built for ranking. [PDF](https://aclanthology.org/2025.acl-long.450.pdf), read in parts.
