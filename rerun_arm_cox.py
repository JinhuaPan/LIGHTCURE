from pathlib import Path
import os,sys,importlib.util,json
os.environ['OMP_NUM_THREADS']='2';os.environ['OPENBLAS_NUM_THREADS']='2';os.environ['MKL_NUM_THREADS']='2'
import pandas as pd,numpy as np
B=Path(r'D:\Python代码\IRE预测模型');W=B/'output/LIGHTCURE_Publication_Package/Diffusion_Code_Correction_20261111'
sys.path.insert(0,str(B))
spec=importlib.util.spec_from_file_location('coxtable',B/'generate_cox_ltp_rfa_ire_table.py');c=importlib.util.module_from_spec(spec);spec.loader.exec_module(c)
oldsel=pd.read_pickle(W/'build/old_selection.pkl');sel=pd.read_pickle(W/'results/selection/corrected_tables.pkl')
assert set(oldsel['V_Postop_Dynamic'].Variable)==set(sel['V_Postop_Dynamic'].Variable)
pre=oldsel['V_Preop_Final'].Variable.tolist();post=oldsel['V_Postop_Dynamic'].Variable.tolist()
final=list(dict.fromkeys(pre+post));roles={v:'Final preoperative model' for v in pre}
for v in post:roles[v]='Final dynamic model' if v not in roles else 'Final preoperative and dynamic models'
oldroot=B/'output/cox_ltp_rfa_ire要';out=W/'results/arm_cox';out.mkdir(exist_ok=True)
before=pd.read_pickle(W/'build/main_before.pkl');after=pd.read_pickle(W/'build/main_after.pkl')
u={};m={};report={}
for arm in ['RFA','IRE']:
 old=before.loc[before.Treatment.eq(arm)];new=after.loc[after.Treatment.eq(arm)]
 u[arm]=pd.read_csv(oldroot/f'Cox_LTP_{arm}_Univariable_All_Candidates.csv')
 check=c.fit_univ(old,['Restricted_Diffusion_post6m']).iloc[0]
 target=u[arm].set_index('Variable').loc['Restricted_Diffusion_post6m']
 for k in ['HR','HR_CI_Lower','HR_CI_Upper','P_value']:assert np.isclose(check[k],target[k],rtol=1e-7,atol=1e-90),(arm,k,check[k],target[k])
 upd=c.fit_univ(new,['Restricted_Diffusion_post6m']).iloc[0]
 mask=u[arm].Variable.eq('Restricted_Diffusion_post6m')
 for k in upd.index:
  if k in u[arm]:u[arm].loc[mask,k]=upd[k]
 baseline=c.fit_multiv(old,post).set_index('Variable')
 oldmulti=pd.read_csv(oldroot/f'Cox_LTP_{arm}_Multivariable_Dynamic.csv').set_index('Variable')
 keys=['HR','HR_CI_Lower','HR_CI_Upper','P_value']
 assert np.allclose(baseline.loc[oldmulti.index,keys],oldmulti[keys],rtol=1e-6,atol=1e-10),arm
 newmulti=c.fit_multiv(new,post)
 pretab=pd.read_csv(oldroot/f'Cox_LTP_{arm}_Multivariable_Preop.csv')
 m[arm]=pd.concat([pretab,newmulti],ignore_index=True).drop_duplicates('Variable',keep='first')
 newmulti.to_csv(out/f'Cox_LTP_{arm}_Multivariable_Dynamic.csv',index=False,encoding='utf-8-sig')
 u[arm].to_csv(out/f'Cox_LTP_{arm}_Univariable_All_Candidates.csv',index=False,encoding='utf-8-sig')
 report[arm]={'baseline_reproduced':True,'corrected_univariable':upd.to_dict(),'corrected_multivariable':newmulti.set_index('Variable').loc['Restricted_Diffusion_post6m'].to_dict()}
 print(arm,report[arm],flush=True)
finaltable=c.build_table_frame(u['RFA'],m['RFA'],u['IRE'],m['IRE'],final,roles)
finaltable.to_csv(out/'Supplementary_Cox_Final_Corrected.csv',index=False,encoding='utf-8-sig')
allvars=u['RFA'].Variable.tolist()
c.build_table_frame(u['RFA'],m['RFA'],u['IRE'],m['IRE'],allvars,roles).to_csv(out/'Supplementary_Cox_All_Candidates_Corrected.csv',index=False,encoding='utf-8-sig')
(out/'verification.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf8')
print('COX COMPLETE')
