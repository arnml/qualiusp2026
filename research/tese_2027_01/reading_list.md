# Thesis reading list: the papers we use

_Updated 2027-01-01. Same text as the study Doc; photos and page snapshots are left out._

Read the four papers under **Start here** in order, then the core group by theme. Background is for when a question sends you there.

Our question: how much of the gain of an iterative evidence selector comes from just following names from one passage to the next, and can a method of ours do better on passages that only repeat the name.

Each paper has a line saying how much of it was actually read:

- **Read directly:** the page text itself, in the parts named.
- **Full text, by tool:** the whole text went through a tool that summarizes it. This is not a line-by-line reading, so check every number in the PDF before you cite it.
- **Partial, abstract only, not opened:** exactly that.

## Start here

### 1. MuSiQue: Multihop Questions via Single-hop Question Composition (2021)

- **Authors:** Harsh Trivedi, Niranjan Balasubramanian, Tushar Khot, Ashish Sabharwal
- **Where:** Stony Brook University; Allen Institute for AI
- **Context:** many “multi-hop” datasets could be solved by shortcuts, without connecting two facts.
- **Contribution:** builds 2 to 4 hop questions by chaining single-hop questions where each step needs the previous answer. This is our dataset.
- **Limitations:** the authors say the connectedness filter is applied only to the first question, and the filters use transformers. Our own reading: nothing stops the next passage from repeating the bridge name.
- **Why it matters to us:** that repeated name is exactly the shortcut we study.
- **Look for:** how distractor passages are retrieved without the intermediate answers.
- **Read:** full text, by tool (figures not seen). [arXiv](https://arxiv.org/abs/2108.00573)

### 2. End-to-End Beam Retrieval for Multi-Hop Question Answering (2023)

- **Authors:** Jiahao Zhang, Haiyang Zhang, Dongmei Zhang, Yong Liu, Shen Huang
- **Where:** Beijing University of Posts and Telecommunications; Tencent Research
- **Context:** picking evidence one step at a time can fail early and never recover.
- **Contribution:** trains the selector over all steps and keeps several chains alive. On MuSiQue it reports 79.31 exact evidence match with a large model.
- **Limitations:** training cost grows with the beam; weak on its own in open-domain search.
- **Why it matters to us:** it is the iterative selector we compare against, at our small size.
- **Look for:** what the model reads at each step, and that a beam of 3 or 4 does worse.
- **Read:** full text, by tool. [arXiv](https://arxiv.org/abs/2308.08973)

**Do later papers say it relies on surface hints?** I found none that does. I screened the titles of 119 citing works and opened only a few, so I could have missed one. Neither the authors nor the critics tested it by hiding or swapping names.

- **GRITHopper (2025):** reports that Beam Retrieval “degrades substantially under out-of-distribution evaluation” and tends to stop too early. It blames overfitting, not word overlap. [arXiv](https://arxiv.org/abs/2503.07519), read in parts, by tool.
- **Dua et al. (2021):** about a different HotpotQA selector: it “exploits lexical cues like ‘founded’ in the second passage”. [ACL Anthology](https://aclanthology.org/2021.emnlp-main.561/), read in parts, by tool.
- **ChainCheck (2026):** for evidence scorers on HotpotQA, matching the bridge name or title alone reaches the top score on its chain test. [arXiv](https://arxiv.org/abs/2611.11965), read in parts, by tool.
- **Against the idea:** Sidiropoulos et al. (2021) report that dense retrievers, including an iterative one, often fail to capture exact word overlap. So “only word matching” is too strong as a general claim. [arXiv](https://arxiv.org/abs/2106.08433), read in parts, by tool.

### 3. Reranking Misses the Bridge: Grounded-Bridge Reranking (2026)

- **Authors:** Jeewoo Yoon, Seong Choi, Jinyoung Han
- **Where:** Raondata; Sungkyunkwan University
- **Context:** rerankers drop the later passage because it talks about a “bridge” entity that the question never names.
- **Contribution:** one language model call writes the chain, and the entity brings the passage back. Giving the right bridge lifts last-step accuracy on MuSiQue from 54.2% to 74.6%; a control entity gives 51.3%.
- **Limitations:** one encoder and one reader; cannot handle bridges without a proper name.
- **Why it matters to us:** its “wrong entity” control is the design we copied for exp37.
- **Look for:** how the control entity is matched to the true one.
- **Read:** full text, by tool. [arXiv](https://arxiv.org/abs/2612.06892)

### 4. Evidence Graph Reranking, EGR (2026)

- **Authors:** Angshul Majumdar
- **Where:** not shown in what I could open
- **Context:** ranking passages one by one misses passages that only make sense together.
- **Contribution:** no training: a small reranker’s score plus a bonus when a passage already chosen mentions this passage’s title. On MuSiQue it goes from 19.33 to 27.00 (all evidence in 3 passages).
- **Limitations:** needs explicit title mentions; does not measure answers; never compares with a trained step-by-step selector.
- **Why it matters to us:** it is the closest work. “One pass plus links helps” is not our novelty.
- **Look for:** the formula, and which comparisons are missing.
- **Read:** the paper’s PDF was **not opened** (the site blocked my browser). I read the author’s [code repository](https://github.com/AngshulMajumdar/Evidence-Graph-Reranker), including its method notes and article.

## Core: shortcuts, how to fight them, and our neighbors

### 5. Compositional Questions Do Not Necessitate Multi-hop Reasoning (2019)

- **Authors:** Sewon Min, Eric Wallace, Sameer Singh, Matt Gardner, Hannaneh Hajishirzi, Luke Zettlemoyer
- **Where:** University of Washington; Allen Institute for AI; University of California, Irvine
- **Context:** HotpotQA was treated as a test of multi-hop reasoning.
- **Contribution:** a model that reads one paragraph at a time still scores 67 F1. Stronger distractors lower it, but retraining recovers much of the loss.
- **Limitations (our reading):** about HotpotQA and reading comprehension, not evidence selection.
- **Why it matters to us:** harder distractors alone do not force reasoning. A committee may ask this.
- **Look for:** the adversarial distractor experiment.
- **Read:** full text, by tool. [ACL Anthology](https://aclanthology.org/P19-1416/)

### 6. Is Multihop QA in DiRe Condition? (2020)

- **Authors:** Harsh Trivedi, Niranjan Balasubramanian, Tushar Khot, Ashish Sabharwal
- **Where:** Stony Brook University; Allen Institute for AI
- **Context:** a correct answer does not show that the model connected the facts.
- **Contribution:** a probe that measures “disconnected reasoning”, and a dataset change that reduces it.
- **Limitations:** assumes facts have no order; behavior on partial contexts may differ from full ones; it does not check how facts are combined.
- **Why it matters to us:** it gives a test we can borrow: remove one piece of evidence and see if the model notices.
- **Look for:** the sufficiency test.
- **Read:** sections 1 to 6 and appendices, by tool (results table not readable). [arXiv](https://arxiv.org/abs/2005.00789)

### 7. Don’t Take the Easy Way Out: debiasing with ensembles (2019)

- **Authors:** Christopher Clark, Mark Yatskar, Luke Zettlemoyer
- **Where:** University of Washington; Allen Institute for AI
- **Context:** models learn dataset shortcuts and fail outside the training data.
- **Contribution:** first train a model that only sees the shortcut, then train the main model together with it, so the main model learns the rest. At test, keep only the main model.
- **Limitations:** the shortcut must be known in advance; it costs accuracy inside the training domain; one weight was tuned on the test set.
- **Why it matters to us:** our proposed method comes from this idea, with name links as the shortcut model.
- **Look for:** the product formula and the “learned mixin”.
- **Read:** full text, by tool. [arXiv](https://arxiv.org/abs/1909.03683)

### 8. Unlearn Dataset Bias by Fitting the Residual, DRiFt (2019)

- **Authors:** He He, Sheng Zha, Haohan Wang
- **Where:** Amazon Web Services; New York University; Carnegie Mellon University
- **Context:** same problem as Clark, in natural language inference.
- **Contribution:** the same math told as fitting what the biased model cannot explain.
- **Limitations:** needs prior knowledge of the bias; if the bias explains everything, there is nothing left to learn from; a too strong bias model removes useful information.
- **Why it matters to us:** its second limitation is our main risk, because the bridge name is mostly a correct clue.
- **Look for:** the training in two steps.
- **Read:** sections 1 to 4.4 and the appendix, by tool, from two sources. [arXiv](https://arxiv.org/abs/1908.10763)

### 9. Why Overparameterization Exacerbates Spurious Correlations (2020)

- **Authors:** Shiori Sagawa, Aditi Raghunathan, Pang Wei Koh, Percy Liang
- **Where:** Stanford University
- **Context:** larger models can be worse on the rare cases where the shortcut is wrong.
- **Contribution:** upweighting those rare cases does not help such models; removing part of the common cases does.
- **Limitations:** simplified synthetic settings and a linear analysis; subsampling throws data away.
- **Why it matters to us:** training uses only 6 random wrong passages per step, so first check whether our models fail on decoys they never trained on.
- **Look for:** the difference between memorizing rare cases and learning them.
- **Read:** parts only. [PDF](https://proceedings.mlr.press/v119/sagawa20a/sagawa20a.pdf)

### 10. S²LMR: Supervised Sequential Long-Context Multi-Step Retriever (2026)

- **Authors:** Qiang Hu, Kaiyi Ji
- **Where:** University at Buffalo
- **Context:** simple supervised step-by-step selectors lag behind.
- **Contribution:** fixes the gap between training and use (harder negatives, noisy earlier picks, position) and gets close to the best, with about 2 hours of training.
- **Limitations:** no limitations section; no results by number of hops; no released code that we found.
- **Why it matters to us:** the nearest neighbor in cost, and the paper that started our low-rank idea.
- **Look for:** where its negative examples come from.
- **Read:** full text, by tool. [arXiv](https://arxiv.org/abs/2611.28995)

### 11. Title Anchors Help, Tested Co-occurrence Edges Do Not (2026)

- **Authors:** Yawar Azad
- **Where:** Government College of Engineering and Technology, Jammu, India
- **Context:** many systems build entity graphs; it is unclear which links help.
- **Contribution:** turns each link type on and off. Title links help, entity to entity links do not; on news text the graph hurts.
- **Limitations:** needs titles that are entity names; corpus built only from question paragraphs.
- **Why it matters to us:** the best example of how to ablate links, which our method needs.
- **Look for:** the plan fixed before the test.
- **Read:** almost all, directly. [arXiv](https://arxiv.org/abs/2612.36692)

## Background, when a question sends you there

- [Recurrent retrieval over reasoning paths](https://arxiv.org/abs/1911.10470) (2019): “encode once, then pick step by step” is old.
- [Select, Answer and Explain](https://arxiv.org/abs/1911.00484) (2019): attention between documents, a baseline we still owe.
- [HopRetriever](https://arxiv.org/abs/2012.15534) (2020): the text around a link carries signal.
- [Cross-encoders implement a kind of BM25](https://arxiv.org/abs/2502.04645) (2025): why word matching is the natural null hypothesis.
- [Debiasing makes bias more accessible](https://arxiv.org/abs/2109.04095) (2021): debiasing does not erase the shortcut from the model.
- [Foundations of shortcut learning](https://arxiv.org/abs/2310.16228) (2023): an easy feature can beat a reliable one.
- [Avoiding Reasoning Shortcuts](https://arxiv.org/abs/1906.07132) (2019): adversarial training helps only partly.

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
