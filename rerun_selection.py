from pathlib import Path
import os,sys,json,copy
B=Path(r'D:\Python代码\IRE预测模型');W=B/'output/LIGHTCURE_Publication_Package/Diffusion_Code_Correction_20261111'
os.environ['LIGHTCURE_RESULT_ROOT']=str(W/'results');os.environ['OMP_NUM_THREADS']='2';os.environ['OPENBLAS_NUM_THREADS']='2';os.environ['MKL_NUM_THREADS']='2'
sys.path.insert(0,str(B))
import pandas as pd,numpy as np
if hasattr(sys.stdout,'reconfigure'):sys.stdout.reconfigure(encoding='utf-8')
old=pd.read_pickle(W/'build/old_selection.pkl')
before=pd.read_pickle(B/'Sensitivity_Complete_With_Derived_Repaired__Main_Imputed__cache.pkl')
assert len(before)==5228 and (before.Restricted_Diffusion_post6m==.8).sum()==329
after=before.copy();after.loc[after.Restricted_Diffusion_post6m==.8,'Restricted_Diffusion_post6m']=1
pd.to_pickle(before,W/'build/main_before.pkl');pd.to_pickle(after,W/'build/main_after.pkl')
source=(B/'1特征筛选.py').read_text(encoding='utf8')
source=source.replace('df = pd.read_excel(FILE_PATH, sheet_name=SHEET_NAME)','df = _input.copy()')
source=source[:source.index('out = OUTPUT_DIR + "Feature_Selection_v8_ClinicalPlusDD.xlsx"')]
start=source.index('# 5. STEP 1:')
prefix=source[:start]
g={'__file__':str(B/'1特征筛选.py'),'__name__':'__correction_replay__','_input':before}
exec(compile(prefix,str(B/'1特征筛选.py'),'exec'),g)
test=g['univ_cox'](['Restricted_Diffusion_post6m']).iloc[0]
oldrow=old['Univ_Cox_Postop'].set_index('Variable').loc['Restricted_Diffusion_post6m']
for key in ['HR','HR_CI_Lower','HR_CI_Upper','P_value']:
 assert np.isclose(test[key],oldrow[key],rtol=1e-7,atol=1e-90),(key,test[key],oldrow[key])
print('Baseline affected univariable Cox reproduced.',flush=True)
# Replay the same prespecified code; only the source value is changed.
g['_input']=after
exec(compile(prefix,str(B/'1特征筛选.py'),'exec'),g)
orig_cv=g['cv_aic']
def cv_reuse_unchanged_preop(X,penalizer,n_splits,l1_ratio=1.0):
 if n_splits==5:
  r=old['LASSO_CV_Preop'].iloc[np.argmin(np.abs(old['LASSO_CV_Preop'].penalizer-penalizer))]
  assert np.isclose(r.penalizer,penalizer,rtol=1e-10)
  return float(r.cv_aic),float(r.se)
 result=orig_cv(X,penalizer,n_splits,l1_ratio)
 print(f'Postoperative penalty {penalizer:.5g}: AIC {result[0]:.8g}',flush=True)
 return result
g['cv_aic']=cv_reuse_unchanged_preop
exec(compile(source[start:],str(B/'1特征筛选.py'),'exec'),g)
assert g['V_preop_final']==old['V_Preop_Final'].Variable.tolist()
assert np.allclose(g['univ_preop_df'][['HR','P_value']],old['Univ_Cox_Preop'][['HR','P_value']],equal_nan=True)
tables={k:v.copy() for k,v in old.items()}
tables.update(DataDriven_Postop=pd.DataFrame({'Variable':g['V_postop_data_driven']}),V_Postop_Dynamic=pd.DataFrame({'Variable':g['V_postop_final']}),Univ_Cox_Postop=g['univ_postop_df'],LASSO_CV_Postop=g['detail_postop'],Cox_Multiv_Postop=g['multiv_results']['术后动态监测模型'])
tables['Summary'].loc[tables['Summary'].Parameter=='术后LASSO_惩罚(1SE)','Value']=round(float(g['pen_postop']),5)
out=W/'results/selection';out.mkdir(exist_ok=True)
pd.to_pickle(tables,out/'corrected_tables.pkl')
for name,table in tables.items():table.to_csv(out/(name+'.csv'),index=False,encoding='utf-8-sig')
payload={name:[list(table.columns)]+table.replace([np.inf,-np.inf],np.nan).astype(object).where(pd.notna(table),None).values.tolist() for name,table in tables.items()}
(out/'corrected_tables.json').write_text(json.dumps(payload,ensure_ascii=False,allow_nan=False),encoding='utf8')
g['make_selection_figure'](str(out/'Figure_FeatureSelection_4Panel'))
g['make_legacy_selection_figures'](str(out))
manifest=g['build_manifest'](data_driven_preop=g['V_preop_data_driven'],final_preop=g['V_preop_final'],data_driven_postop=g['V_postop_data_driven'],final_postop=g['V_postop_final'],metadata={'development_sample_size':int(g['N']),'development_event_count':int(g['event'].sum()),'preop_total_cap':20,'postop_total_cap':30,'selection_script':'1特征筛选.py','correction':'Restricted_Diffusion_post6m 0.8 to 1, author instruction 2026-11-11'})
(out/'LIGHTCURE_feature_manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf8')
comparison={'baseline_affected_cox_reproduced':True,'preop_results_unchanged':True,'postop_old':old['V_Postop_Dynamic'].Variable.tolist(),'postop_new':g['V_postop_final'],'target_new':g['univ_postop_df'].set_index('Variable').loc['Restricted_Diffusion_post6m'].to_dict()}
(out/'comparison.json').write_text(json.dumps(comparison,ensure_ascii=False,indent=2),encoding='utf8')
print('SELECTION COMPLETE',flush=True)
