"""Post hoc calendar-year sensitivity. Reads locked data/models, writes new audit outputs only."""
from pathlib import Path
import ast,copy,json,pickle,warnings
import numpy as np,pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score
from scipy.stats import spearmanr
import statsmodels.api as sm
import torch
from torch import nn
from torch.utils.data import DataLoader,TensorDataset
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import NearestNeighbors
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

B=Path(r'D:\Python代码\IRE预测模型');W=B/'output/LIGHTCURE_Publication_Package/Expert_Revision_20261111';A=W/'analysis';F=W/'figures'
M=B/'output/LIGHTCURE_results要/03_模型构建与迁移'
torch.set_num_threads(2)
warnings.filterwarnings('ignore',category=FutureWarning)
d=pd.read_pickle(B/'Sensitivity_Complete_With_Derived_Repaired__Main_Imputed__cache.pkl')
info=json.loads((M/'model_info_clinical_plus_dd_preop.json').read_text(encoding='utf-8'))
features=info['preop_vars']
with (M/'model_results_bundle.pkl').open('rb') as f:rb=pickle.load(f)
with (M/'LIGHTCURE_IRE_Transfer_Predictions.pkl').open('rb') as f:ib=pickle.load(f)
complete=d[features].notna().all(axis=1)&d.LTP_status.notna()
c=d[complete].copy();dev=c.index[(c.Treatment=='RFA')&(c.Center=='浙一')].to_numpy()
rtrain,rval=train_test_split(dev,test_size=.3,random_state=42,stratify=d.loc[dev,'LTP_status'])
rext=c.index[(c.Treatment=='RFA')&(c.Center!='浙一')].to_numpy()
ii=np.asarray(ib['all_ire']['original_indices'],int)
itrain=ii[ib['all_ire']['train_positions']];ival=ii[ib['all_ire']['validation_positions']]
iext=np.array(sorted(set(ii)-set(itrain)-set(ival)))
p=pd.DataFrame(index=d.index);p['arm']=d.Treatment;p['event']=d.LTP_status.astype(int)
p['year']=pd.to_datetime(d.Procedure_Date,errors='coerce').dt.year
p['followup_recorded']=pd.to_numeric(d['Duration_of_follow_up_(months)'],errors='coerce')
p['followup_analysis']=pd.to_numeric(d.Verified_Follow_Up_Months,errors='coerce')
p['score']=np.nan;p['score_cal']=np.nan;p['partition']='outside_model'
splits={'RFA':{'train':rtrain,'val':rval,'test':rext},'IRE':{'train':itrain,'val':ival,'test':iext}}
for key,idx in [('train',rtrain),('val',rval),('ext1',rext)]:
    assert np.array_equal(p.loc[idx,'event'].to_numpy(),rb['cohorts'][key]['labels'])
    p.loc[idx,'score']=rb['cohorts'][key]['preds'];p.loc[idx,'score_cal']=rb['cohorts'][key]['preds_cal']
for arm,ss in splits.items():
    for k,idx in ss.items():p.loc[idx,'partition']=k
assert np.array_equal(p.loc[ii,'event'],ib['all_ire']['labels'])
p.loc[ii,'score']=ib['all_ire']['raw_predictions']['scratch']
p.loc[ii,'score_cal']=ib['all_ire']['isotonic_predictions']['scratch']
ire_threshold=float(np.median(p.loc[itrain,'score_cal']))
p['high']=False
p.loc[p.arm=='RFA','high']=p.loc[p.arm=='RFA','score_cal']>=.5
p.loc[p.arm=='IRE','high']=p.loc[p.arm=='IRE','score_cal']>ire_threshold
assert len(rext)==1126 and len(iext)==111
assert abs(roc_auc_score(p.loc[rext,'event'],p.loc[rext,'score'])-.8442663817663817)<1e-8
assert abs(roc_auc_score(p.loc[iext,'event'],p.loc[iext,'score'])-.763)<.001
p.index.name='row_index';p.to_csv(A/'calendar_patient_linked_analysis.csv',encoding='utf-8-sig')

def pctci(y,score,seed=20261111,nboot=1000):
    y=np.asarray(y,int);score=np.asarray(score,float)
    if len(np.unique(y))<2:return np.nan,np.nan,np.nan,0
    point=roc_auc_score(y,score);rng=np.random.default_rng(seed);v=[]
    for _ in range(nboot):
        j=rng.integers(0,len(y),len(y))
        if len(np.unique(y[j]))==2:v.append(roc_auc_score(y[j],score[j]))
    lo,hi=np.quantile(v,[.025,.975]);return float(point),float(lo),float(hi),len(v)
summary=[]
for arm in ['RFA','IRE']:
    q=p[p.arm==arm];dates=pd.to_datetime(d.loc[q.index,'Procedure_Date'],errors='coerce')
    summary.append({'arm':arm,'n':len(q),'events':int(q.event.sum()),'event_percent':100*q.event.mean(),'followup_median':q.followup_recorded.median(),'followup_q1':q.followup_recorded.quantile(.25),'followup_q3':q.followup_recorded.quantile(.75),'analysis_followup_median':q.followup_analysis.median(),'analysis_followup_q1':q.followup_analysis.quantile(.25),'analysis_followup_q3':q.followup_analysis.quantile(.75),'valid_dates':int(q.year.notna().sum()),'missing_dates':int(q.year.isna().sum()),'date_min':str(dates.min()),'date_max':str(dates.max())})
year_rows=[]
for year in [*range(2006,2025),None]:
    row={'year':int(year) if year else 'Missing'}
    for arm in ['RFA','IRE']:
        q=p[(p.arm==arm)&(p.year.eq(year) if year else p.year.isna())]
        row[arm+'_n']=len(q);row[arm+'_events']=int(q.event.sum());row[arm+'_percent']=100*q.event.mean() if len(q) else None
    year_rows.append(row)
pd.DataFrame(summary).to_csv(A/'cohort_followup_and_events.csv',index=False,encoding='utf-8-sig')
pd.DataFrame(year_rows).to_csv(A/'calendar_enrolment_by_year.csv',index=False,encoding='utf-8-sig')

eval_rows=[];risk_rows=[]
for arm in ['RFA','IRE']:
    test=p.loc[splits[arm]['test']].copy()
    groups={'All locked test patients':test,'Known procedure year':test[test.year.notna()],'Common calendar interval 2016-2023':test[test.year.between(2016,2023)],'Before 2021':test[test.year<2021],'2021 onward':test[test.year>=2021],'Missing procedure year':test[test.year.isna()]}
    for label,q in groups.items():
        if not len(q):continue
        auc,lo,hi,nb=pctci(q.event,q.score)
        eval_rows.append({'arm':arm,'subset':label,'n':len(q),'events':int(q.event.sum()),'auc':auc,'auc_low':lo,'auc_high':hi,'bootstrap_valid':nb,'high_n':int(q.high.sum()),'high_events':int(q.loc[q.high,'event'].sum()),'low_n':int((~q.high).sum()),'low_events':int(q.loc[~q.high,'event'].sum())})
    # Same known-date test patients in both models. No outcome-driven threshold changes.
    q=test[test.year.notna()].copy();q['high_int']=q.high.astype(int);q['year_centered']=q.year-q.year.mean()
    for label,terms in [('Unadjusted',['high_int']),('Adjusted for procedure year',['high_int','year_centered'])]:
        try:
            fit=sm.GLM(q.event,sm.add_constant(q[terms]),family=sm.families.Binomial()).fit()
            ci=fit.conf_int().loc['high_int']
            risk_rows.append({'arm':arm,'model':label,'n':len(q),'events':int(q.event.sum()),'high_n':int(q.high.sum()),'high_events':int(q.loc[q.high,'event'].sum()),'low_n':int((~q.high).sum()),'low_events':int(q.loc[~q.high,'event'].sum()),'OR':float(np.exp(fit.params['high_int'])),'OR_low':float(np.exp(ci[0])),'OR_high':float(np.exp(ci[1])),'p':float(fit.pvalues['high_int'])})
        except Exception as exc:risk_rows.append({'arm':arm,'model':label,'error':str(exc)})
pd.DataFrame(eval_rows).to_csv(A/'locked_model_calendar_performance.csv',index=False,encoding='utf-8-sig')
pd.DataFrame(risk_rows).to_csv(A/'calendar_adjusted_risk_strata.csv',index=False,encoding='utf-8-sig')
print('LOCKED EVALUATION',json.dumps({'cohort':summary,'evaluation':eval_rows,'risk':risk_rows},ensure_ascii=False),flush=True)

# Post hoc paired retraining: same dated patients, unchanged original split membership,
# same architecture/optimization; the only feature difference is the procedure year.
tree=ast.parse((B/'2模块一模型构建.py').read_text(encoding='utf-8-sig'))
nodes=[n for n in tree.body if isinstance(n,ast.ClassDef) and n.name in ['MissingAdaptiveEncoder','LIGHTCURE_RFA','FocalLoss']]
ns={'torch':torch,'nn':nn};exec(compile(ast.Module(body=nodes,type_ignores=[]),'source_architecture','exec'),ns)
Net=ns['LIGHTCURE_RFA'];Loss=ns['FocalLoss']
def smote_training_only(x,y,seed,k):
    """Standard minority-neighbour interpolation, avoiding incompatible imblearn/sklearn versions."""
    minority=x[y==1];n_add=int((y==0).sum()-(y==1).sum())
    if n_add<=0:return x,y
    neighbours=NearestNeighbors(n_neighbors=k+1).fit(minority).kneighbors(minority,return_distance=False)[:,1:]
    rng=np.random.RandomState(seed);draw=rng.randint(0,neighbours.size,size=n_add)
    rows=np.floor_divide(draw,k);cols=np.mod(draw,k);steps=rng.uniform(size=n_add)[:,None]
    new=minority[rows]+steps*(minority[neighbours[rows,cols]]-minority[rows])
    return np.vstack([x,new]).astype('float32'),np.concatenate([y,np.ones(n_add,dtype='float32')])
def make_x(train,idx,add_year):
    arrays=[]
    for col in features:
        s=d[col];a=pd.to_numeric(s,errors='coerce')
        if a.notna().sum()!=s.notna().sum():
            levels=sorted(d.loc[train,col].dropna().astype(str).unique());mp={v:i for i,v in enumerate(levels)}
            a=s.astype(str).map(mp)
        median=pd.to_numeric(a.loc[train],errors='coerce').median()
        arrays.append(a.loc[idx].fillna(median).to_numpy(float))
    if add_year:arrays.append(p.loc[idx,'year'].to_numpy(float))
    return np.column_stack(arrays)
def fit_pair(arm,seed,add_year):
    torch.manual_seed(seed);np.random.seed(seed)
    ss={k:np.asarray([i for i in v if pd.notna(p.loc[i,'year'])]) for k,v in splits[arm].items()}
    xs={k:make_x(ss['train'],v,add_year) for k,v in ss.items()}
    sc=StandardScaler().fit(xs['train']);xs={k:sc.transform(v).astype('float32') for k,v in xs.items()}
    ys={k:p.loc[v,'event'].to_numpy('float32') for k,v in ss.items()}
    xtr,ytr=xs['train'],ys['train']
    if arm=='IRE':
        npos=int(ytr.sum())
        if npos>=2:xtr,ytr=smote_training_only(xtr,ytr,seed,min(3,npos-1))
    tr=DataLoader(TensorDataset(torch.tensor(xtr),torch.tensor(ytr)),batch_size=64,shuffle=True)
    model=Net(xs['train'].shape[1],xs['train'].shape[1]);opt=torch.optim.Adam(model.parameters(),lr=1e-4,weight_decay=5e-4)
    scheduler=torch.optim.lr_scheduler.ReduceLROnPlateau(opt,mode='max',factor=.5,patience=10 if arm=='RFA' else 5)
    loss=Loss(.75,2.);best=-np.inf;bad=0;best_state=None;best_epoch=0
    def predict(x):
        model.eval()
        with torch.no_grad():return model(torch.tensor(x),torch.ones((len(x),0))).numpy()
    for epoch in range(200):
        model.train()
        for xb,yb in tr:
            if len(xb)<2:continue
            opt.zero_grad();z=model(xb,torch.ones((len(xb),0)));err=loss(z,yb);err.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.);opt.step()
        val=roc_auc_score(ys['val'],predict(xs['val']));scheduler.step(val)
        if val>best:best=val;best_epoch=epoch+1;best_state=copy.deepcopy(model.state_dict());bad=0
        else:bad+=1
        if bad>=(20 if arm=='RFA' else 30):break
    model.load_state_dict(best_state)
    scores={k:predict(v) for k,v in xs.items()}
    cutoff=float(np.quantile(scores['train'],.75))
    result={'arm':arm,'seed':seed,'add_year':add_year,'train_n':len(ss['train']),'train_events':int(ys['train'].sum()),'validation_n':len(ss['val']),'validation_events':int(ys['val'].sum()),'test_n':len(ss['test']),'test_events':int(ys['test'].sum()),'best_epoch':best_epoch,'validation_auc':float(best),'test_auc':float(roc_auc_score(ys['test'],scores['test'])),'cutoff_top_quartile':cutoff}
    stem=f'{arm}_seed{seed}_'+('with_year' if add_year else 'without_year')
    torch.save(model.state_dict(),A/(stem+'.pth'))
    with (A/(stem+'_preprocessing.pkl')).open('wb') as f:pickle.dump({'scaler':sc,'features':features+(['procedure_year'] if add_year else []),'training_indices':ss['train'],'test_indices':ss['test'],'threshold':cutoff},f)
    pd.DataFrame({'row_index':ss['test'],'event':ys['test'],'prediction':scores['test'],'high_top_quartile':scores['test']>=cutoff}).to_csv(A/(stem+'_test_predictions.csv'),index=False)
    print('REFIT',json.dumps(result),flush=True)
    return result,scores['test'],ys['test']
refit=[];pairs=[]
for arm in ['RFA','IRE']:
    for seed in [42,20261111,20261112]:
        a,sa,y=fit_pair(arm,seed,False);b,sb,yb=fit_pair(arm,seed,True);assert np.array_equal(y,yb)
        refit.extend([a,b]);rng=np.random.default_rng(20261111);diff=[]
        for _ in range(1000):
            j=rng.integers(0,len(y),len(y))
            if len(np.unique(y[j]))>1:diff.append(roc_auc_score(y[j],sb[j])-roc_auc_score(y[j],sa[j]))
        lo,hi=np.quantile(diff,[.025,.975])
        pairs.append({'arm':arm,'seed':seed,'train_n':a['train_n'],'validation_n':a['validation_n'],'test_n':a['test_n'],'test_events':a['test_events'],'auc_without_year':a['test_auc'],'auc_with_year':b['test_auc'],'delta_auc':b['test_auc']-a['test_auc'],'delta_low':float(lo),'delta_high':float(hi),'spearman':float(spearmanr(sa,sb).statistic),'top_quartile_agreement':float(((sa>=a['cutoff_top_quartile'])==(sb>=b['cutoff_top_quartile'])).mean())})
        pd.DataFrame(pairs).to_csv(A/'paired_calendar_retraining.csv',index=False,encoding='utf-8-sig')
pd.DataFrame(refit).to_csv(A/'calendar_retraining_details.csv',index=False,encoding='utf-8-sig')
result={'cohort':summary,'year_counts':year_rows,'locked_evaluation':eval_rows,'risk_associations':risk_rows,'retraining_pairs':pairs,'retraining_details':refit,'risk_thresholds':{'RFA_calibrated':.5,'IRE_isotonic_strict_greater_than':ire_threshold},'interpretation':['Post hoc sensitivity analyses, not prespecified analyses.','Static endpoint is documented LTP over available follow-up, not a 24-month endpoint.','Year missingness limits calendar-year inference.','Retraining uses identical dated-case subsets within original partitions and does not replace the locked primary models.','No IRE fixed values or matching results were modified.']}
(A/'calendar_analysis_results.json').write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=True),encoding='utf-8')
plt.rcParams.update({'font.family':'Arial','font.size':10,'axes.spines.top':False,'axes.spines.right':False})
colors={'RFA':'#BE725A','IRE':'#16877F'}
fig,ax=plt.subplots(1,2,figsize=(12,4.5),gridspec_kw={'width_ratios':[1.5,1]})
yr=pd.DataFrame(year_rows[:-1]);x=np.arange(len(yr))
for off,arm in [(-.2,'RFA'),(.2,'IRE')]:ax[0].bar(x+off,yr[arm+'_n'],width=.4,color=colors[arm],label=arm)
ax[0].set_xticks(x,yr.year.astype(str),rotation=60);ax[0].set_ylabel('Patients with a recorded procedure year');ax[0].legend(frameon=False);ax[0].set_title('A  Calendar-year distribution',loc='left',fontweight='bold')
for j,arm in enumerate(['RFA','IRE']):
    q=p[p.arm==arm];known=q.year.notna().sum();ax[1].barh(j,known/len(q)*100,color=colors[arm]);ax[1].barh(j,q.year.isna().sum()/len(q)*100,left=known/len(q)*100,color='#D7DDE0');ax[1].text(2,j,f'{known}/{len(q)} known',va='center',color='white',weight='bold')
ax[1].set_yticks([0,1],['RFA','IRE']);ax[1].set_xlim(0,100);ax[1].set_xlabel('Patients (%)');ax[1].set_title('B  Availability of procedure year',loc='left',fontweight='bold');fig.tight_layout();fig.savefig(F/'Calendar_enrolment.png',dpi=300);fig.savefig(F/'Calendar_enrolment.pdf');plt.close(fig)
fig,axes=plt.subplots(1,2,figsize=(12,5.3),sharex=True)
labels=['All locked test patients','Known procedure year','Common calendar interval 2016-2023','Before 2021','2021 onward','Missing procedure year']
short=['All test patients','Known year','2016–2023','Before 2021','2021 onward','Missing year']
for ax,arm,letter in zip(axes,['RFA','IRE'],['A','B']):
    q=pd.DataFrame(eval_rows);q=q[q.arm==arm].set_index('subset')
    for i,(label,labelshort) in enumerate(zip(labels,short)):
        if label not in q.index:continue
        row=q.loc[label]
        if np.isfinite(row.auc):
            ax.errorbar(row.auc,5-i,xerr=[[row.auc-row.auc_low],[row.auc_high-row.auc]],fmt='o',color=colors[arm],capsize=3)
            ax.text(.985,5-i,f"{int(row.n)}/{int(row.events)}",ha='right',va='center',fontsize=8)
        else:ax.text(.55,5-i,'Not estimable',va='center',fontsize=8)
    ax.set_yticks(range(6),short[::-1]);ax.set_xlim(.3,1);ax.axvline(.5,color='#B3B9BC',ls='--',lw=.8);ax.set_xlabel('AUROC (95% CI)');ax.set_title(f'{letter}  {arm} locked test cohort',loc='left',fontweight='bold');ax.text(.985,5.65,'N / events',ha='right',fontsize=8)
fig.tight_layout();fig.savefig(F/'Calendar_locked_model_performance.png',dpi=300);fig.savefig(F/'Calendar_locked_model_performance.pdf');plt.close(fig)
print('COMPLETE',json.dumps({'pairs':pairs,'files':str(A)},ensure_ascii=False),flush=True)
