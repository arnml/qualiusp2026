"""Exploratory, after the registered result: role signal with mention order averaged out. Run: python role_signal.py"""
import json,sys,numpy as np
sys.path.insert(0,'.')
from roles import build,FAMILIES
from scipy.stats import t
raw={(z["model"],z["seed"]):np.array(z["roles"]) for z in map(json.loads,open('results/raw.jsonl'))}
it=build(); fam=np.array([i['family'] for i in it]); cue=np.array([i['cue'] for i in it])
def ci(v):
    h=t.ppf(.975,len(v)-1)*v.std(ddof=1)/len(v)**.5; return f"{v.mean():6.3f} [{v.mean()-h:6.3f},{v.mean()+h:6.3f}]"
bf=lambda x: np.array([x[fam==f].mean() for f in range(24)])
keep={}
print('Margins in logits, mean over seeds, 95% t interval over 24 relations')
for m in ["hotpot_start","question_only","mismatched","evidence","rank2","vectors_only"]:
    A=[];H=[];O=[];S=[];B=[]
    for s in ((0,) if m=="hotpot_start" else (0,1,2)):
        w=raw[m,s][:,:4]  # holder a:first,second ; holder b:first,second (asked person first/second)
        role=(w[:,0]+w[:,1]-w[:,2]-w[:,3])/4         # + when a preferred when a holds the role
        first=(w[:,0]-w[:,1]-w[:,2]+w[:,3])/4         # + when first-mentioned preferred
        base=w.mean(1)
        H.append(role);O.append(first);B.append(np.abs(base)); 
        # order-corrected accuracy: does swapping the roles move the margin the right way?
        A.append((role>0).astype(float)); S.append(np.abs(raw[m,s][:,4]-raw[m,s][:,5])/2)
    H,O,A,B,S=[np.mean(x,0) for x in (H,O,A,B,S)]
    keep[m]=bf(A),bf(H)
    print(f"{m:14s} role shift right way {ci(bf(A))} | role effect {ci(bf(H))} | first-mention {ci(bf(O))} | |item bias| {B.mean():.3f} | single-name effect {S.mean():.3f}")
for a,b in (("evidence","mismatched"),("evidence","question_only"),("rank2","mismatched"),("evidence","hotpot_start")):
    print(a,'-',b,'right way',ci(keep[a][0]-keep[b][0]),'effect',ci(keep[a][1]-keep[b][1]))
print('by family evidence',dict(zip([f[1].split()[1] for f in FAMILIES],keep['evidence'][0].round(2)))); print('mismatched',keep['mismatched'][0].round(2)); print('start',keep['hotpot_start'][0].round(2))
