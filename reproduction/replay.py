"""Replay the archived analysis from scored outcomes. Derived from Notebook 02."""
import sys, io, os, json, csv, gzip, zipfile, hashlib, math, random, re, string, platform
from collections import Counter
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
from IPython.display import display, Image

def check(ok, why):
    if not ok:
        raise ValueError(why)

def sha(b):
    return hashlib.sha256(b).hexdigest()

def canonical(x):
    return json.dumps(x,ensure_ascii=False,sort_keys=True,separators=(',',':'),allow_nan=False).encode()


mpl.use("Agg")
root = Path(__file__).resolve().parent
raw = (root / 'outcomes.csv').read_bytes()
check(sha(raw) == '0862b9c473fa16358b00cd64b4d102f03cc8732762417613e13c928226784eee', 'Changed outcomes')
dest = root
datasets={'D01':'SQuAD','D02':'NewsQA','D03':'HotpotQA'}
arms={'S':'BM25','D':'Dense','H':'Hybrid'}
targets=[80,85,90,95]
def eid(a,k,method):
    base=1+'SDH'.index(a)+9*(k==5)
    return f"E{base+{'Raw':0,'CP':3,'RA':6}[method]:02d}"


records = list(csv.DictReader(io.StringIO(raw.decode())))
check(len(records)==9000, 'Row count')
Q = {d:{} for d in datasets}
for r in records:
    Q[r['dataset']][r['qid']] = dict(group=r['group'],split=r['split'])
for d in datasets:
    Q[d] = dict(sorted(Q[d].items(),key=lambda pair:int(pair[0])))
data=pd.DataFrame(records).astype({'k':int,'score':float,'live':int,'em':int})
data['error']=data.support.eq('0')
print('PASS • 9,000 paired rows •',data.live.sum(),'non-empty rows')

def make_splits(d):
    rows=list(Q[d].values())
    counts=Counter(q['group'] for q in rows)
    initial=frozenset(q['group'] for q in rows if q['split']=='cal')
    check(all(q['split']==('cal' if q['group'] in initial else 'test') for q in rows),'Original group overlap')
    sets=[initial]
    for seed in range(50):
        groups=list(counts)
        random.Random(d+str(seed)).shuffle(groups)
        ways={0:frozenset()}
        for g in groups:
            for u in list(ways):
                v=u+counts[g]
                if v<=200:
                    ways.setdefault(v,ways[u]|{g})
            if 200 in ways: break
        sets.append(ways[200])
    check(len(set(sets))==51,'Duplicate split')
    mask=np.array([[q['group'] in c for q in rows] for c in sets],dtype=bool)
    check(np.all(mask.sum(axis=1)==200),'Wrong calibration size')
    return mask
masks={d:make_splits(d) for d in datasets}
assignments=pd.DataFrame([(b,d,i,q['group'],'cal' if masks[d][b,j] else 'test')
    for d in datasets for b in range(51) for j,(i,q) in enumerate(Q[d].items())],
    columns=['split_id','dataset','qid','group','role'])
check(len(assignments)==76500 and assignments.groupby(['split_id','dataset','group']).role.nunique().max()==1,'Group overlap')
print('PASS • 51 partitions per dataset • 200 calibration / 300 test • no group overlap')

def calibrate(scores,errors,target):
    n=len(scores)
    rank=((n+1)*target+99)//100
    threshold=np.partition(np.where(errors,scores,-1.),rank-1)[rank-1] if rank<=n else np.inf
    return rank,float(threshold)

def measures(n,returned,unsupported,exact):
    return (100*(1-unsupported/n),100*exact/returned if returned else np.nan,100*returned/n)

def matched(live,kept,unsupported,exact):
    check(0<=kept<=live,'Impossible matched count')
    p=kept/live if live else 0.
    return p*unsupported,p*exact

check([calibrate(np.arange(200),np.ones(200,bool),t)[0] for t in targets]==[161,171,181,191],'Rank rounding')
check(calibrate(np.ones(200),np.zeros(200,bool),95)[1]==-1,'All safe')
tie=calibrate(np.full(200,.5),np.ones(200,bool),90)[1]
check(tie==.5 and not (.5>tie),'Ties')
check(math.isinf(calibrate(np.ones(2),np.ones(2,bool),95)[1]),'Small calibration sample')
check(matched(10,5,3,7)==(1.5,3.5) and matched(0,0,0,0)==(0.,0.) and np.isnan(measures(300,0,0,0)[1]),'Baseline or empty cell')
print('PASS • ranks, ties, sentinel, empty sets and expected counts')

metrics=['factuality','correctness','nonempty']
results,thresholds,decisions=[],[],[]
def add_result(b,d,k,a,method,t,n,u,e):
    exp=eid(a,k,method)
    tag=exp+'_'+d+('_RAW' if not t else f'_T{t}')
    results.append([b,tag,d,k,a,exp,method,t,300,n,u,e,*measures(300,n,u,e)])
for (d,k,a),block in data.groupby(['dataset','k','arm'],sort=True):
    block=block.set_index('qid').loc[list(Q[d])]
    check(len(block)==500,'Incomplete condition')
    live=block.live.to_numpy(bool)
    err=block.error.to_numpy(bool)
    em=block.em.to_numpy(bool)
    score=block.score.to_numpy(float)
    for b,cal in enumerate(masks[d]):
        raw_keep=live & ~cal
        n0=int(raw_keep.sum())
        u0=int(err[raw_keep].sum())
        e0=int(em[raw_keep].sum())
        add_result(b,d,k,a,'Raw',0,n0,u0,e0)
        previous=raw_keep
        for t in targets:
            rank,cut=calibrate(score[cal],err[cal],t)
            keep=raw_keep & (score>cut)
            check(not (keep & ~previous).any(),'Non-nested decisions')
            previous=keep
            n=int(keep.sum())
            u=int(err[keep].sum())
            e=int(em[keep].sum())
            add_result(b,d,k,a,'CP',t,n,u,e)
            add_result(b,d,k,a,'RA',t,n,*matched(n0,n,u0,e0))
            thresholds.append([b,d,k,a,eid(a,k,'CP'),t,200,int(err[cal].sum()),rank,cut,n0-n])
            if b==0:
                decisions.extend((d,block.index[j],k,a,eid(a,k,'CP'),t,score[j],cut,int(live[j]),int(keep[j]),
                                  int(keep[j] and err[j]),int(keep[j] and em[j])) for j in np.flatnonzero(~cal))
results=pd.DataFrame(results,columns=['split_id','configuration','dataset','k','arm','experiment','method','target',
                                      'questions','returned','unsupported','exact']+metrics)
thresholds=pd.DataFrame(thresholds,columns=['split_id','dataset','k','arm','experiment','target','cal_n','cal_errors','rank','threshold','removed'])
decisions=pd.DataFrame(decisions,columns=['dataset','qid','k','arm','experiment','target','score','threshold','live','keep','unsupported','exact'])
check(len(results)==8262 and not results.duplicated(['split_id','configuration']).any(),'Result count')
check(len(thresholds)==3672 and len(decisions)==21600,'Incomplete thresholds or decisions')
check(results.groupby('split_id').size().eq(162).all() and results.experiment.nunique()==18,'Experiment grid')
check(results[metrics].min().min()>=0 and results[metrics].max().max()<=100,'Invalid percentage')
print('PASS • 162 primary + 8,100 sensitivity rows • 3,672 independent threshold fits')

idx=['split_id','k','arm','experiment','method','target']
grouped=results.groupby(idx)[metrics]
macro=grouped.mean().where(grouped.count()==3).reset_index()
macro['dataset']='Macro'
all_levels=pd.concat([results[idx+['dataset']+metrics],macro],ignore_index=True)
def stability(table,keys,columns):
    repeats=table.loc[table.split_id>0].groupby(keys)[columns]
    check(repeats.size().eq(50).all(),'Incomplete sensitivity rows')
    complete=repeats.count()==50
    return pd.concat([repeats.mean().where(complete).add_suffix('_mean'),
                      repeats.std().where(complete).add_suffix('_sd'),
                      repeats.count().add_suffix('_defined')],axis=1).reset_index()
summary=stability(all_levels,['dataset','experiment','k','arm','method','target'],metrics)
primary=macro.loc[macro.split_id==0].sort_values(['experiment','target'])
def show(frame):
    display(frame.reset_index(drop=True).round(3))
print('Primary split • raw and 90% target • equal dataset weights • percentages')
show(primary.loc[primary.target.isin([0,90]),['experiment','k','arm','method']+metrics])
print('Hybrid CP by dataset • 90% target • percentages')
show(results.loc[(results.split_id==0)&(results.arm=='H')&(results.method=='CP')&(results.target==90),
                 ['dataset','experiment','k','returned']+metrics])

pairs=[]
cols=[m+'_pp' for m in metrics]
for (b,d),frame in all_levels.groupby(['split_id','dataset']):
    lookup={(r.k,r.arm,r.method,r.target):np.array([r.factuality,r.correctness,r.nonempty]) for r in frame.itertuples()}
    def compare(rq,tag,t,terms):
        effect=np.zeros(3)
        formula=[]
        for sign,k,a,m in terms:
            effect+=sign*lookup[k,a,m,0 if m=='Raw' else t]
            formula.append(('+' if sign==1 else '-')+eid(a,k,m))
        pairs.append([b,d,rq,tag,t,' '.join(formula).lstrip('+'),*effect])
    def diff(k,a,m,k2,a2,m2):
        return [(1,k,a,m),(-1,k2,a2,m2)]
    def interaction(k,a,k2,a2):
        return diff(k,a,'CP',k,a,'Raw')+diff(k2,a2,'Raw',k2,a2,'CP')
    for k in (3,5):
        for a in 'SD':
            compare('RQ2',f'K{k}_H-{a}_Raw',0,diff(k,'H','Raw',k,a,'Raw'))
        for t in targets:
            for a in 'SDH':
                for m in ['Raw','RA']:
                    compare('RQ1',f'K{k}_{a}_CP-{m}',t,diff(k,a,'CP',k,a,m))
            for a in 'SD':
                compare('RQ2',f'K{k}_H-{a}_CP',t,diff(k,'H','CP',k,a,'CP'))
                compare('RQ2',f'K{k}_H-{a}_interaction',t,interaction(k,'H',k,a))
    for a in 'SDH':
        compare('RQ3',a+'_K5-K3_Raw',0,diff(5,a,'Raw',3,a,'Raw'))
        for t in targets:
            compare('RQ3',a+'_K5-K3_CP',t,diff(5,a,'CP',3,a,'CP'))
            compare('RQ3',a+'_K5-K3_interaction',t,interaction(5,a,3,a))
pairs=pd.DataFrame(pairs,columns=['split_id','dataset','rq','comparison','target','formula']+cols)
pair_summary=stability(pairs,['dataset','rq','comparison','target','formula'],cols)
focus=pairs.loc[(pairs.split_id==0)&(pairs.dataset=='Macro')&(pairs.target==90)]
check(not pairs.duplicated(['split_id','dataset','comparison','target']).any(),'Duplicate comparison')
print('Primary differences • 90% • percentage points')
show(focus.loc[focus.comparison.str.contains('H') & ~focus.comparison.str.contains('interaction'),['rq','comparison','formula']+cols])
print('Filtering changes • 90% • percentage points')
show(focus.loc[focus.comparison.str.contains('interaction'),['rq','comparison','formula']+cols])

cell=['split_id','dataset','k','arm','target']
cp=results[results.method=='CP'].set_index(cell).sort_index()
ra=results[results.method=='RA'].set_index(cell).sort_index()
check(cp.index.equals(ra.index) and cp.returned.equals(ra.returned),'RA coverage mismatch')
base=results[results.method=='Raw'].set_index(cell[:-1]).sort_index()
cut_lookup=thresholds.set_index(cell).threshold.to_dict()
for key,g in data.groupby(['dataset','k','arm']):
    d,k,a=key
    rows=g.set_index('qid').loc[list(Q[d])]
    sc=rows.score.to_numpy()
    bad=rows.error.to_numpy()
    for b,cal in enumerate(masks[d]):
        errors=sorted(sc[bad & cal])
        for t in targets:
            j=math.ceil(201*t/100)-(200-len(errors))
            expected=errors[j-1] if j>0 else -1.
            check(expected==cut_lookup[b,d,k,a,t],'Threshold recheck failed')
for key,r in ra.iterrows():
    orig=base.loc[key[:-1]]
    if r.returned>0:
        check(abs(r.correctness-orig.correctness)<1e-9,'RA accuracy')
    check(abs(r.unsupported*orig.returned-orig.unsupported*r.returned)<1e-8,'RA expectation')
    check(cp.loc[key,'factuality']+1e-9>=orig.factuality,'Filtering introduced errors')
by=['dataset','k','arm','target']
observed=decisions.groupby(by)[['keep','unsupported','exact']].sum().sort_index()
expected=cp.loc[0,['returned','unsupported','exact']].sort_index()
check(observed.index.equals(expected.index) and np.array_equal(observed.values,expected.values),'Primary counts')
check(np.allclose(pairs.loc[pairs.comparison.str.endswith('CP-RA'),'nonempty_pp'],0),'Matched comparison')
print('PASS • primary counts, 3,672 cutoffs, matched counts and paired differences verified')
print('Where did filtering remove answers? Original partition, hybrid only.')
show(thresholds.query("split_id==0 and arm=='H'").pivot(index=['dataset','k'],columns='target',values='removed').reset_index())

figfiles={}
palette={'S':'#395890','D':'#b15421','H':'#00756a'}
labels=['Marginal factuality (%)','Exact match among returns (%)','Non-empty responses (%)']
mpl.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,
    'axes.spines.right':False,'axes.edgecolor':'#9aabb7','axes.labelcolor':'#223449',
    'text.color':'#142c41','xtick.color':'#344d60','ytick.color':'#344d60','svg.fonttype':'none',
    'svg.hashsalt':'hybrid02','axes.titleweight':'bold'})
def savefig(fig,stem):
    for fmt in ['png','svg']:
        buf=io.BytesIO()
        fig.savefig(buf,format=fmt,dpi=300,facecolor='white',bbox_inches='tight',pad_inches=.16,metadata={'Date':None} if fmt=='svg' else {})
        figfiles['figures/'+stem+'.'+fmt]=buf.getvalue()
    preview=io.BytesIO()
    fig.savefig(preview,format='png',dpi=105,bbox_inches='tight')
    plt.close(fig)
    display(Image(data=preview.getvalue()))
fig,axes=plt.subplots(2,3,figsize=(11.2,5.7),sharey='col')
fig.subplots_adjust(top=.79,bottom=.15,hspace=.32,wspace=.26,left=.09,right=.98)
fig.text(.025,.96,'Retrieval performance across conformal targets',fontsize=16,weight='bold')
fig.text(.025,.905,'Original split   /   Equal weights for SQuAD, NewsQA and HotpotQA',color='#456078')
for i,k in enumerate([3,5]):
    for j,m in enumerate(metrics):
        ax=axes[i,j]
        ax.grid(axis='y',color='#dde5ea',lw=.8)
        ax.set_axisbelow(True)
        for a,marker,style in zip(arms,['s','^','o'],['--',':','-']):
            f=primary[(primary.arm==a)&(primary.k==k)&(primary.method=='CP')].sort_values('target')
            ax.plot(f.target,f[m],marker=marker,ls=style,lw=2,color=palette[a],label=arms[a],ms=5)
        if i==0: ax.set_title(labels[j],fontsize=10,pad=10)
        if j==0: ax.set_ylabel('Top-'+str(k),weight='bold',labelpad=10)
        ax.set_xticks(targets,[f'{t}%' for t in targets])
        ax.margins(y=.14)
fig.legend(*axes[0,0].get_legend_handles_labels(),loc='upper right',bbox_to_anchor=(.99,.945),frameon=False,ncol=3)
fig.text(.53,.035,'Nominal factuality target',ha='center',weight='bold')
savefig(fig,'01_target_sweep')
fig,axes=plt.subplots(1,3,figsize=(11.7,4.7))
fig.subplots_adjust(top=.72,bottom=.18,wspace=.26,left=.176,right=.984)
fig.text(.025,.944,'Hybrid retrieval at the 90% target',fontsize=16,weight='bold')
fig.text(.025,.877,'Paired macro differences in percentage points     /     Positive values favor the first method',color='#456078')
tags=['K3_H_CP-Raw','K5_H_CP-Raw','K3_H_CP-RA','K5_H_CP-RA','K3_H-S_CP','K5_H-S_CP','K3_H-D_CP','K5_H-D_CP','H_K5-K3_CP']
ticks=['CP − raw   ·   3','CP − raw   ·   5','CP − random   ·   3','CP − random   ·   5','CP − BM25 CP   ·   3','CP − BM25 CP   ·   5','CP − dense CP   ·   3','CP − dense CP   ·   5','CP   ·   Top-5 − Top-3']
pri=focus.set_index('comparison').loc[tags]
rep=pair_summary.query("target==90 and dataset=='Macro'").set_index('comparison').loc[tags]
y=np.arange(len(tags))
for j,m in enumerate(cols):
    ax=axes[j]
    ax.axvline(0,color='#778991',lw=1)
    ax.grid(axis='x',color='#e6eaed')
    ax.set_axisbelow(True)
    for h in [1.5,3.5,5.5,7.5]: ax.axhline(h,color='#e6eaed',lw=.9)
    ax.errorbar(rep[m+'_mean'],y+.10,xerr=rep[m+'_sd'],fmt='o',ms=4,color='#395890',capsize=2,lw=1.3,label='50 splits • mean ± 1 SD')
    ax.scatter(pri[m],y-.10,marker='D',color='#b15421',s=25,zorder=5,label='Original split')
    ax.set_yticks(y,ticks if j==0 else ['']*len(tags))
    ax.tick_params(axis='y',length=0,pad=8)
    ax.spines['left'].set_visible(False)
    ax.set_ylim(len(y)-.5,-.55)
    ax.set_title(['Marginal factuality','Exact match among returns','Non-empty rate'][j],fontsize=10,pad=10)
fig.legend(*axes[0].get_legend_handles_labels(),loc='lower center',ncol=2,frameon=False,bbox_to_anchor=(.55,.01))
savefig(fig,'02_paired_effects')
artifacts=figfiles.copy()
def table(name,df):
    artifacts[name+'.csv']=df.to_csv(index=False,lineterminator='\n',na_rep='').encode()
table('primary/01_dataset_results',results[results.split_id==0])
table('primary/02_macro_results',primary)
table('primary/03_paired_comparisons',pairs[pairs.split_id==0])
table('primary/04_hybrid_at_90',focus[focus.comparison.str.contains('H')])
table('primary/05_cp_decisions',decisions)
table('sensitivity/01_outcomes',summary)
table('sensitivity/02_comparisons',pair_summary)
table('all/results',results)
table('all/macro',macro)
table('all/paired_comparisons',pairs)
table('all/thresholds',thresholds)
table('all/partitions',assignments)
table('experiment_key',pd.DataFrame([(eid(a,k,m),k,a,arms[a],m) for k in [3,5] for m in ['Raw','CP','RA'] for a in arms],
                                    columns=['experiment','k','arm','retriever','method']))
guide="""HYBRID RAG   /   ANALYSIS 02

Start with primary/02_macro_results.csv and primary/04_hybrid_at_90.csv.
Use primary/01_dataset_results.csv to inspect each dataset separately.
D01 = SQuAD, D02 = NewsQA, D03 = HotpotQA. S = BM25, D = Dense, H = Hybrid RRF.
Read qid and group as strings. IDs are local to outcomes.csv.
Target 0 means raw generation. CP uses a fitted threshold. RA gives exact
expectations under uniform random selection of the same number of live answers.
RA unsupported and exact counts can be fractional. No RA draws were simulated.
Experiment numbers are defined in experiment_key.csv.

Factuality = 100 × (1 − unsupported returns / all test questions).
Correctness = 100 × exact matches / returned answers. Blank if no answers.
Nonempty = 100 × returned answers / all test questions. All three are percentages.
Macro is the equal-weight mean of all three datasets. Differences are in percentage points.
Formula signs identify the direction of each paired contrast. Interactions compare
the CP-minus-raw change of the first system with the corresponding change of the second.
The matched baseline assesses score selectivity. It is not a calibrated method.
A score of −1 denotes an empty answer. A threshold of −1 retains all live answers.

Primary split = 0. Target 90 is primary. Other targets are sensitivity analyses.
Splits 1–50 reuse answers and labels. Their sample SD describes split sensitivity,
not uncertainty across independent generations. No significance tests are implied.
Group assignment uses a first-feasible subset sum after shuffling source groups
with random.Random(dataset ID + str(split_id − 1)). Exact assignments are included.
The saved group split limits overlap but does not imply independent questions.
Some benchmark examples were examined in earlier development work.
Factuality depends on automated support labels. Exact match may miss paraphrases.
The short-answer filter suppresses an entire answer. It does not edit individual claims.
The 90% target concerns marginal unsupported-answer risk, not accuracy among returns.

figures/ contains PNG previews and editable SVG versions. The figures use different
axis ranges for different outcomes. Keep the separate Notebook 01 archive for reproduction.
"""
artifacts['README.txt']=guide.encode()

expected_hashes = {
    "all/macro.csv": "2103776582e04b9ce091ea40932ce23956b682b29dbf33cab9234c548e7ce7c3",
    "all/paired_comparisons.csv": "937a11bd69e498693384323055eb631575a2ccb428d888b5e98c141021157b88",
    "all/partitions.csv": "1c3e369701287277cd0c2b97e164c5df34089dd04883e79dd440428074e051c8",
    "all/results.csv": "b5456c92ffe318b230d98084f41a49895a610915becb1c908be361c1993b5c82",
    "all/thresholds.csv": "4ee8d0d84fe448c9cbb354344a07f06d0f6548583af2b47c8f30249be482aaca",
    "experiment_key.csv": "ba359ab3de3257d01b96ebc066ddefcff8a1e376971b8f8a6a7ce7b6ecc86857",
    "primary/01_dataset_results.csv": "b657bf03c03debaf605574a58995e0db35908575f189b7af772a867a17753668",
    "primary/02_macro_results.csv": "064133616b5e3790062643985af934013a5e19c2cce8844199b416c78a1201f3",
    "primary/03_paired_comparisons.csv": "6f2c7e774ebe84fe49b5cfb0ff2b8d533e2c1e82a797a2b3d822df143965a306",
    "primary/04_hybrid_at_90.csv": "a2b1b71bb8ded0e2e6e96ca537f83ccdf5419a7de76d89ac27002594179cbd07",
    "primary/05_cp_decisions.csv": "f4598110b47f810acd5e7e8a725f8a6b3d0a64a9f191adb6042d55cad02e402d",
    "sensitivity/01_outcomes.csv": "5f587b7d00c09f0d4ed4c11f71e2b2c62adc1e74890eac07fa4a4d5ba9ade498",
    "sensitivity/02_comparisons.csv": "32645d4540bf6597603d4803cffd9ac44b5f5a84be69f663d9f245822098e29e"
}
for name,digest in expected_hashes.items():
    check(sha(artifacts[name])==digest, 'Archived result mismatch: '+name)
audit=dict(input_sha256=sha(raw),sha256={n:sha(v) for n,v in artifacts.items()})
artifacts['manifest.json']=json.dumps(audit,indent=2).encode()
buffer=io.BytesIO()
with zipfile.ZipFile(buffer,'w',compression=zipfile.ZIP_DEFLATED) as archive:
    for n,v in sorted(artifacts.items()):
        archive.writestr(n,v)
def validate_zip(contents):
    with zipfile.ZipFile(io.BytesIO(contents)) as z:
        check(z.testzip() is None and set(z.namelist())==set(artifacts),'Invalid analysis archive')
        check(all(sha(z.read(n))==digest for n,digest in audit['sha256'].items()),'Export mismatch')
        check(len(pd.read_csv(io.BytesIO(z.read('all/results.csv'))))==8262,'Incomplete CSV')
validate_zip(buffer.getvalue())
path=dest/'replay.zip'
temp=path.with_suffix('.zip.part')
temp.write_bytes(buffer.getvalue())
validate_zip(temp.read_bytes())
os.replace(temp,path)
check(sha(path.read_bytes())==sha(buffer.getvalue()),'Final file mismatch')
print('PASS • 8,262 result rows • 51 partitions • 0 API calls')
print('Saved',path)
print('Verified all 13 CSV files against archived results with recoded IDs.')
