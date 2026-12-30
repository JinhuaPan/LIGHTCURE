"""Run with Python, NumPy and pandas. Recomputes selected results from frozen predictions. Figure 5 c/d/g/h use historical follow-up durations, which differ from recorded event times. The other source scripts use the original training environment and paths."""
from pathlib import Path
import json, math
import pandas as pd
import numpy as np
root=Path(__file__).resolve().parent.parent
f=root/'data/figure5'
def read(p):return pd.read_csv(p,low_memory=False,float_precision='round_trip')
def auc(y,s):
 y=np.array(y,int);r=pd.Series(np.array(s)).rank().to_numpy();n=int(y.sum())
 return round(float((r[y==1].sum()-n*(n+1)/2)/(n*(len(y)-n))),6)
def km(t,e):
 t=np.array(t,float);e=np.array(e,int);S=1.
 assert np.all(t>0)
 for u in np.unique(t[(e==1)&(t<=24)]):S*=1-((t==u)&(e==1)).sum()/(t>=u).sum()
 return round(float(100*(1-S)),1)
main=read(root/'data/main_analysis.csv')
scores=read(f/'all_scores.csv').sort_values('row_index')
assert np.array_equal(main.release_row,scores.row_index) and np.array_equal(main.Treatment,scores.Treatment) and np.array_equal(main.LTP_status,scores.LTP_status)
test=read(root/'data/static_predictions.csv')
out={}
for arm in ['RFA','IRE']:
 a=main[main.Treatment==arm];t=test[(test.arm==arm)&(test.partition=='test')]
 r={'N':len(a),'LTP':int(a.LTP_status.sum()),'test_AUROC':auc(t.event,t.score)}
 for name in ['matched','three_high','composite_profile']:
  d=read(f/(name+'.csv'));d=d[d.Treatment==arm];s=scores.set_index('row_index').loc[d.Source_index]
  assert np.allclose(d.RFA_score,s.P_RFA_calibrated) and np.allclose(d.IRE_score,s.P_IRE_calibrated)
  if name=='matched':
   assert d.Pair_ID.nunique()==258
   r['matched']=[len(d),int(d.LTP_event.sum()),int(d.Own_high.sum()),int(((d.Own_high==1)&(d.Other_high==0)).sum())]
  if name=='three_high':
   q=d[d.J_survival_included==1]
   r['three_high']=[len(d),int((d.Other_score<d.Own_score).sum()),len(q),km(q.J_time_months,q.J_event)]
  if name=='composite_profile':r['composite']=[len(d),int(d.i_LTP_24m.count()),int(d.i_LTP_24m.sum())]
 out[arm]=r
assert out['RFA']['three_high']==[99,93,98,31.4] and out['IRE']['three_high']==[21,17,21,9.5]
assert out['RFA']['composite']==[47,36,14] and out['IRE']['composite']==[33,25,0]
assert out['RFA']['matched']==[258,50,111,23] and out['IRE']['matched']==[258,40,232,186]
p=read(root/'data/shadow_predictions.csv')
for k,month in [('T0',0),('T1M',1),('T1',3),('T3',6)]:
 q=p[p['Eligible_'+k]==1];y=q['Label_'+k]
 out['shadow_month_'+str(month)]=[len(q),int(y.sum()),auc(y,q['P_LTP_'+k+'_cal'])]
q=read(root/'data/dynamic_predictions.csv').query('landmark_month==6')
out['internal_month_6_AUROC']=auc(q.True_Label,q.Calibrated_Prediction)
d=read(root/'data/reader.csv')
for phase in ['Phase1','Phase2']:
 pred=d[[k for k in d if phase+'_LTP' in k]]
 assert pred.shape==(200,6)
 out[phase]=dict(sensitivity=round(float(pred.loc[d.LTP_status==1].to_numpy().mean()),5),mean_seconds=round(float(d[[k for k in d if phase+'_阅读时间' in k]].to_numpy().mean()),3))
assert [round(out['shadow_month_'+str(k)][2],3) for k in (0,1,3,6)]==[.719,.710,.794,.874]
assert round(out['internal_month_6_AUROC'],3)==.911
m=read(f/'matched.csv')
for panel,arm,group in [('c','RFA','Own_high'),('d','RFA','After_high'),('g','IRE','Own_high'),('h','IRE','After_high')]:
 q=m[m.Treatment==arm];t=q.Plot_months.to_numpy();e=q.Plot_event.to_numpy();g=q[group].to_numpy()
 obs=var=0.
 for u in np.unique(t[e==1]):
  risk=int((t>=u).sum());high=int(((t>=u)&(g==1)).sum());events=int(((t==u)&(e==1)).sum())
  obs+=int(((t==u)&(e==1)&(g==1)).sum())-high*events/risk
  if risk>1:var+=high*(risk-high)*events*(risk-events)/(risk**2*(risk-1))
 out['Fig5_'+panel+'_as_plotted_p']=math.erfc(abs(obs)/math.sqrt(2*var))
 assert math.isclose(out['Fig5_'+panel+'_as_plotted_p'],{'c':2.4786257320190134e-22,'d':5.4517196706140214e-17,'g':0.08968114251263927,'h':0.6049623415923322}[panel],rel_tol=1e-8)
print(json.dumps(out,indent=2))
