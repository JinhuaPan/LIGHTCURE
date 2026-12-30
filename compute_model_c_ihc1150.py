import os, random, numpy as np, pandas as pd, torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score
from lightcure_feature_config import get_preop_features

SEED=42
np.random.seed(SEED); random.seed(SEED); torch.manual_seed(SEED)
torch.set_num_threads(2)
ROOT=r"D:\Python代码\IRE预测模型"
SRC=r"D:\浙一\Papers\IRE预测模型\最终分析数据\Sensitivity_Complete_With_Derived.xlsx"
RISK=os.path.join(ROOT,"output","LIGHTCURE_results","05_反事实与治疗推荐","IHC_Model_Risk_Export","IHC_Model_Predictions_RawComplete.csv")
df=pd.read_excel(SRC,sheet_name="Main_Imputed")
risk=pd.read_csv(RISK)
idx=risk['row_index'].astype(int).to_numpy()
df=df.iloc[idx].reset_index(drop=True)
y=risk['LTP_status'].astype(int).to_numpy()
features=[c for c in get_preop_features() if c in df.columns]
print('n',len(df),'events',y.sum(),'preop',len(features),features)

def matrix(frame, cols):
    out=[]
    for c in cols:
        s=frame[c]; num=pd.to_numeric(s,errors='coerce')
        if num.notna().sum()==s.notna().sum(): out.append(num.to_numpy(float))
        else:
            cats=sorted(s.dropna().astype(str).unique().tolist()); mp={v:i for i,v in enumerate(cats)}
            out.append(s.astype(object).map(lambda v: mp.get(str(v),np.nan) if pd.notna(v) else np.nan).to_numpy(float))
    X=np.column_stack(out).astype(float)
    for j in range(X.shape[1]):
        miss=~np.isfinite(X[:,j])
        if miss.any(): X[miss,j]=np.nanmedian(X[:,j])
    return X

X=matrix(df,features)
triad=[]
for c in ['HSP70','HIF_1A','BCL_2']:
    v=pd.to_numeric(df[c],errors='coerce').to_numpy(float)
    v=np.where(np.isfinite(v),v,np.nanmedian(v)); triad.append((v-v.mean())/(v.std()+1e-8))
Z=np.column_stack(triad)
Xc=np.concatenate([X,Z],axis=1)

class MAE(nn.Module):
    def __init__(self,input_dim,preop_dim):
        super().__init__(); self.preop_dim=preop_dim; self.postop_dim=input_dim-preop_dim
        self.bn=nn.BatchNorm1d(input_dim); self.drop=nn.Dropout(.25)
        self.hidden=nn.Sequential(nn.Linear(input_dim,192),nn.BatchNorm1d(192),nn.ReLU(),nn.Dropout(.25),nn.Linear(192,96),nn.BatchNorm1d(96),nn.ReLU(),nn.Dropout(.35),nn.Linear(96,48),nn.BatchNorm1d(48),nn.ReLU(),nn.Dropout(.45))
        self.out=nn.Linear(48,1)
    def forward(self,x,mask):
        return torch.sigmoid(self.out(self.hidden(self.drop(self.bn(x))))).squeeze(-1)

class Focal(nn.Module):
    def forward(self,p,y):
        ce=nn.functional.binary_cross_entropy(p,y,reduction='none'); pt=torch.where(y==1,p,1-p)
        return (torch.where(y==1,.75,.25)*(1-pt)**2*ce).mean()

def fit_pred(Xmat,tr,te):
    sc=StandardScaler().fit(Xmat[tr]); a=sc.transform(Xmat[tr]).astype('float32'); b=sc.transform(Xmat[te]).astype('float32')
    m=MAE(Xmat.shape[1],Xmat.shape[1]); opt=optim.Adam(m.parameters(),lr=1e-3); lossfn=Focal()
    ds=DataLoader(TensorDataset(torch.from_numpy(a),torch.zeros((len(a),0)),torch.from_numpy(y[tr].astype('float32'))),batch_size=32,shuffle=True)
    m.train()
    for _ in range(120):
        for xb,mb,yb in ds:
            opt.zero_grad(); loss=lossfn(m(xb,mb),yb); loss.backward(); opt.step()
    m.eval()
    with torch.no_grad(): return m(torch.from_numpy(b),torch.zeros((len(b),0))).numpy()

skf=StratifiedKFold(n_splits=5,shuffle=True,random_state=SEED)
oof_c=np.zeros(len(y)); oof_b=np.zeros(len(y))
for i,(tr,te) in enumerate(skf.split(Xc,y),1):
    print('fold',i,flush=True)
    oof_c[te]=fit_pred(Xc,tr,te); oof_b[te]=fit_pred(X,tr,te)

rng=np.random.RandomState(SEED)
def ci(p):
    vals=[]; n=len(y)
    for _ in range(2000):
        ii=rng.randint(0,n,n)
        if y[ii].sum()==0 or y[ii].sum()==n: continue
        vals.append(roc_auc_score(y[ii],p[ii]))
    return float(np.quantile(vals,.025)),float(np.quantile(vals,.975))

rows=[]
for name,p in [('Model-B (preop, calibrated)',risk.P_RFA_calibrated.to_numpy()),('Model-C (preop + observed IHC triad, 5-fold CV)',oof_c),('Preop-only (same 5-fold CV folds, reference)',oof_b)]:
    lo,hi=ci(p); rows.append({'Model':name,'N':len(y),'Events':int(y.sum()),'AUC':roc_auc_score(y,p),'CI_low':lo,'CI_high':hi})
    print(name,rows[-1])
out=os.path.join(ROOT,'output','LIGHTCURE_results','05_反事实与治疗推荐','IHC_Model_Risk_Export','IHC_RawComplete_Model_Comparison.csv')
pd.DataFrame(rows).to_csv(out,index=False)
print(out)
