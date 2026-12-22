"""Exploratory, metadata only: how often does the earlier passage name the next support and a competing candidate? Titles only, so aliases are missed."""
# Metadata only, no model scores. When the correct earlier passage names several candidates, does naming alone identify the next support?
import json,re,sys,unicodedata,collections,numpy as np
def norm(s):
    s=unicodedata.normalize("NFKD",re.sub(r"\([^)]*\)"," ",s).casefold()); s=" ".join(re.findall(r"[^\W_]+","".join(c for c in s if not unicodedata.combining(c))))
    return " "+re.sub(r"^(the|a|an) ","",s)+" "
ids=json.load(open('../exp12_matched_control/split_ids.json'))['train']; train={ids[i] for i in np.random.default_rng(9).permutation(len(ids))[:1000]}
alloc=json.load(open('allocation.json')); flat=lambda z:[x[0] if isinstance(x,list) else x for x in (sum(z.values(),[]) if isinstance(z,dict) else z)]
sets={'train1000':train,'test':set(flat(alloc['test'])),'reserve':set(flat(alloc['reserve']))}
C={k:collections.Counter() for k in [*sets,'all']}; ex=[]
for line in open('../exp08_musique/data/musique_ans_v1.0_train.jsonl',encoding='utf8'):
    r=json.loads(line); P=r['paragraphs']; title=[norm(p['title']) for p in P]
    ch=[d['paragraph_support_idx'] for d in r['question_decomposition']]
    where=[k for k in sets if r['id'] in sets[k]]+['all']
    for t in range(1,len(ch)):
        pre=" ".join(norm(P[i]['title']+' '+P[i]['paragraph_text']) for i in ch[:t])
        named={title[i] for i in range(len(P)) if i not in ch[:t] and title[i].strip() and title[i] in pre}
        tgt=title[ch[t]] in named; qn=norm(r['question']); others={x for x in named if x!=title[ch[t]] and x not in qn}
        for k in where:
            C[k]['steps']+=1; C[k]['target title named']+=tgt; C[k]['target and another candidate named']+=tgt and bool(others); C[k]['only another named']+=(not tgt) and bool(others)
        if tgt and others and 'reserve' in where and len(ex)<4: ex.append((r['question'],P[ch[t]]['title'],[x for x in others][:3],P[ch[t-1]]['paragraph_text'][:260]))
for k in C: print(k,{a:(b,round(100*b/C[k]['steps'],1)) for a,b in C[k].items()})
for e in ex: print(e)
