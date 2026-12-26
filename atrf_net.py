"""ATRF-Net revision: offline benchmark training and reproducible evaluation.
No network traffic is generated or modified. Import functions directly or run CLI.
"""
import argparse, json, math, os, re, time, hashlib, warnings, copy
from pathlib import Path
from dataclasses import dataclass, asdict, replace
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.svm import LinearSVC
from sklearn.metrics import (accuracy_score, precision_recall_fscore_support, average_precision_score,
    roc_auc_score, confusion_matrix, roc_curve, precision_recall_curve)
from sklearn.utils.class_weight import compute_sample_weight
from scipy.stats import binomtest
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

@dataclass
class Config:
    split_seed: int = 42
    seeds: tuple = (42, 123, 2026)
    folds: int = 5
    epochs: int = 100
    patience: int = 20
    batch: int = 512
    lr: float = .001
    base_trees: int = 500
    meta_trees: int = 300
    jobs: int = 2
    alpha: float = .7
    train_eps: float = .1
    epsilons: tuple = (.05, .1, .2)
    pgd_steps: int = 10
    cap: int = 300000
    robustness_cap: int = 0
    output: str = 'results'
    device: str = 'auto'
    quick: bool = False

BENIGN = {'normal','benign','benigntraffic','benign traffic','0'}
def normalise(s):
    return re.sub(r'[^a-z0-9]+',' ',str(s).strip().lower()).strip()

def clean_label(v):
    if pd.isna(v): return None
    s = str(v).strip().replace('�','-')
    k = normalise(s)
    if not k: return None
    if k in {normalise(t) for t in BENIGN}: return 'Benign'
    if k in {'backdoor','backdoors'}: return 'Backdoor'
    return k

def binary_labels(y):
    return np.where(np.asarray(y)=='Benign','Benign','Attack')

def iot_family(v):
    s = clean_label(v)
    if s is None or s=='Benign': return s
    for pat, label in [('ddos','ddos'),('dos','dos'),('mirai','mirai'),('recon','recon'),
                       ('web','web'),('brute','brute force'),('spoof','spoofing'),
                       ('dictionary','brute force'),('dns','spoofing'),
                       ('arp','spoofing'),('mitm','spoofing'),('sql','web'),('xss','web'),
                       ('upload','web'),('browser','web'),('command','web'),('backdoor','web')]:
        if s.startswith(pat): return label
    raise ValueError(f'Unmapped CICIoT2023 label: {v!r}. Check official class taxonomy before continuing.')

def cic_family(v):
    s=clean_label(v)
    if s is None or s=='Benign': return s
    if s.startswith('ddos'): return 'ddos'
    if s.startswith('dos'): return 'dos'
    if 'patator' in s: return 'brute force'
    if 'web attack' in s: return 'web attack'
    if 'infiltration' in s or 'infilteration' in s or 'heartbleed' in s: return 'exploitation infiltration'
    if s=='bot': return 'bot'
    if s.replace(' ','')=='portscan': return 'port scan'
    raise ValueError(f'Unmapped CICIDS2017 label: {v!r}. Consult official taxonomy.')

def canonical_columns(df):
    df=df.copy()
    df.columns=[normalise(c).replace(' ','_') for c in df.columns]
    if df.columns.duplicated().any():
        # CICIDS has a repeated Forward Header Length column. Keep first.
        df=df.loc[:,~df.columns.duplicated()]
    return df

DROP = {'label','attack_cat','attack_category','attack_type','class','target','binary_label',
        'is_attack','attack_label','is_malicious','class_id','attack','traffic_label','id','index','row_id','flow_id','src_ip','dst_ip','source_ip','destination_ip',
        'srcip','dstip','timestamp','time_stamp','stime','ltime','start_time','end_time',
        'source_port','destination_port','src_port','dst_port','sport','dsport','srcport','dstport'}
def strip_data(df, kind, filename):
    df=canonical_columns(df)
    target=next((c for c in (['attack_cat','attack_category','attack_type','label'] if kind in ('original','unsw') else ['label','attack_cat']) if c in df),None)
    if target is None: raise ValueError(f'No expected label in {filename}: {list(df.columns)}')
    raw=df[target]
    if kind in ('original','unsw') and target=='label':
        raise ValueError('Multiclass UNSW-style data require attack_cat, not the binary label.')
    fn=iot_family if kind=='ciciot2023' else (cic_family if kind=='cicids2017' else clean_label)
    lookup={val:fn(val) for val in raw.dropna().unique()}
    y=raw.map(lookup)
    valid=y.notna()
    df=df.loc[valid].drop(columns=[c for c in df.columns if c in DROP or c==target or c.startswith('unnamed')],errors='ignore')
    # Remove arbitrary duplicate IDs and auxiliary target aliases. Retain explicit feature names.
    df=df.replace([np.inf,-np.inf],np.nan)
    df['__label']=y.loc[valid].values
    df['__source']=str(Path(filename).name)
    return df

def csv_paths(path):
    p=Path(path)
    fs=[p] if p.is_file() else sorted(p.rglob('*.csv'))
    if not fs: raise FileNotFoundError(f'No CSV files at {path}. Extract the official CSV archive first.')
    return fs

def read_dataset(path, kind, cap, seed):
    """Deterministic uniform row-priority sample plus rare-class reserve across all files, before dedup and splitting.
    cap=0 means load all. Counts of source rows and retained classes are logged.
    """
    fs=csv_paths(path); rng=np.random.default_rng(seed)
    data=None; reserves={}; seen=0; usable=0; file_rows=[]; source_counts={}; raw_counts={}
    feature_set=None
    for f in fs:
        nrows=0; sha=hashlib.sha256()
        with open(f,'rb') as fh:
            for block in iter(lambda:fh.read(1024*1024),b''): sha.update(block)
        for part in pd.read_csv(f,chunksize=50000,low_memory=False,encoding='utf-8',encoding_errors='replace'):
            nrows+=len(part); seen+=len(part)
            a=strip_data(part,kind,f)
            # Retain pre-mapping counts for precise dataset description.
            names={normalise(c).replace(' ','_'):c for c in part.columns}
            raw_target=next((names[c] for c in (['attack_cat','attack_category','attack_type','label'] if kind in ('original','unsw') else ['label','attack_cat']) if c in names),None)
            for cls,n in part[raw_target].fillna('__missing__').astype(str).value_counts().items(): raw_counts[cls]=raw_counts.get(cls,0)+int(n)
            for cls,n in a['__label'].value_counts().items(): source_counts[cls]=source_counts.get(cls,0)+int(n)
            usable+=len(a); cols=set(a.columns)
            if feature_set is None: feature_set=cols
            if cols!=feature_set: raise ValueError(f'CSV schema mismatch in {f}; use only the matching official feature CSVs.')
            a['__priority']=rng.random(len(a))
            if cap:
                # Add a small predeclared reserve for rare classes, without replacement.
                # Evaluation prevalence is the resulting sampled cohort, not the full population.
                for cls,g in a.groupby('__label'):
                    res=g.nsmallest(500,'__priority')
                    if cls in reserves: res=pd.concat([reserves[cls],res],ignore_index=True).nsmallest(500,'__priority')
                    reserves[cls]=res
            data=a if data is None else pd.concat([data,a],ignore_index=True)
            if cap and len(data)>cap: data=data.nsmallest(cap,'__priority')
        file_rows.append({'file':str(f),'rows':nrows,'sha256':sha.hexdigest()})
    if data is None or not len(data): raise ValueError(f'Empty data: {path}')
    if cap and reserves:
        data=pd.concat([data,*reserves.values()],ignore_index=True).drop_duplicates('__priority').sort_values('__priority')
    data=data.drop(columns='__priority').reset_index(drop=True)
    return data, {'kind':kind,'source_rows':seen,'valid_label_rows':usable,'sampled_rows':len(data),
                  'source_class_counts':source_counts,'raw_label_counts_before_mapping':raw_counts,'files':file_rows,'uniform_cap':cap,'rare_class_reserve_per_class':500 if cap else 0}

def feature_columns(df): return [c for c in df if not c.startswith('__')]
def hashes(df):
    return pd.util.hash_pandas_object(df[feature_columns(df)],index=False).to_numpy()
def deduplicate(df):
    # Feature-only deduplication; retain first independently of label.
    h=hashes(df); pairs=pd.DataFrame({'h':h,'y':df['__label'].to_numpy()})
    bad=pairs.groupby('h').y.nunique(); bad=set(bad[bad>1].index)
    keep=~pairs.h.duplicated()
    return df.loc[keep.values].reset_index(drop=True), {'input':len(df),'rows_in_conflicting_label_groups_diagnostic_only':int(pairs.h.isin(bad).sum()),'retained':int(keep.sum())}
def split_stratified(df, seed):
    # 60/20/20 independent partitions; no target-derived transformations before split.
    y=df['__label']
    if y.value_counts().min()<10: raise ValueError('A retained class has <10 rows: increase cap or predefine a defensible family taxonomy.')
    a,t=train_test_split(df,test_size=.2,stratify=y,random_state=seed)
    tr,v=train_test_split(a,test_size=.25,stratify=a['__label'],random_state=seed)
    return tr.reset_index(drop=True),v.reset_index(drop=True),t.reset_index(drop=True)
def check_split(tr,v,t,out,check_hash_overlap=True):
    h=[set(hashes(x)) for x in (tr,v,t)]
    overlap={'train_validation':len(h[0]&h[1]),'train_test':len(h[0]&h[2]),'validation_test':len(h[1]&h[2])}
    (out/'feature_vector_overlap.json').write_text(json.dumps(overlap,indent=2))
    if check_hash_overlap: assert not any(overlap.values()),'Duplicate feature vectors cross partitions'
    counts=pd.concat([x['__label'].value_counts().rename(n) for x,n in zip((tr,v,t),('train','validation','test'))],axis=1).fillna(0).astype(int)
    counts['total']=counts.sum(axis=1); counts.loc['TOTAL']=counts.sum()
    counts.to_csv(out/'split_counts.csv')
    pd.concat([pd.DataFrame({'partition':n,'feature_hash':hashes(a),'label':a['__label'].to_numpy(),'source_file':a['__source'].to_numpy()}) for n,a in zip(('train','validation','test'),(tr,v,t))],ignore_index=True).to_csv(out/'partition_manifest.csv',index=False)
    return counts
def official_split(train,test,seed):
    train,da=deduplicate(train); test,db=deduplicate(test)
    # Keep official training provenance; remove duplicated test vectors overlapping development.
    test=test.loc[~np.isin(hashes(test),hashes(train))].reset_index(drop=True)
    tr,v=train_test_split(train,test_size=.2,stratify=train['__label'],random_state=seed)
    return (tr.reset_index(drop=True),v.reset_index(drop=True),test), {'official_train_dedup':da,'official_test_dedup':db,'test_after_overlap_removal':len(test)}

class AdaptivePreprocessor:
    """All parameters are estimated from the current fitting partition only.
    Categorical ordinal codes (unknown=-1) are immutable in the perturbation benchmark.
    """
    def __init__(self, adaptive=True, seed=42): self.adaptive=adaptive; self.seed=seed
    def fit(self,X,y):
        self.columns=list(X.columns); self.spec={}; cols=[]; self.categorical=[]
        for c in self.columns:
            s=X[c]; num=pd.to_numeric(s,errors='coerce')
            # Numeric-looking strings accepted; nonnumeric entries treated as categories.
            cat=(s.notna().sum()>0 and num.notna().sum()/s.notna().sum()<.98)
            if cat:
                q=s.astype('string'); mode=q.mode()
                fill=str(mode.iloc[0]) if len(mode) else '__missing__'
                values=sorted(q.fillna(fill).astype(str).unique())
                mp={v:i for i,v in enumerate(values)}
                arr=q.fillna(fill).astype(str).map(mp).to_numpy(dtype=float)
                self.spec[c]=('cat',fill,mp); self.categorical.append(True)
            else:
                num=num.replace([np.inf,-np.inf],np.nan)
                med=float(num.median()) if num.notna().any() else 0.
                arr=num.fillna(med).to_numpy(dtype=float)
                self.spec[c]=('num',med,None); self.categorical.append(False)
            cols.append(arr)
        A=np.column_stack(cols); rng=np.random.default_rng(self.seed)
        self.categorical=np.asarray(self.categorical)
        sigma=A.std(0); self.sensitivity=np.zeros(A.shape[1])
        # Class-order invariant mean absolute one-vs-rest correlation change.
        def corr(U,z):
            U=U-U.mean(0); z=z-z.mean()
            return (U.T@z)/(np.sqrt((U*U).sum(0)*(z*z).sum())+1e-12)
        B=A+rng.normal(size=A.shape)*(.1*sigma)*(~self.categorical)
        for cl in np.unique(y):
            z=(np.asarray(y)==cl).astype(float)
            self.sensitivity+=np.abs(np.abs(corr(A,z))-np.abs(corr(B,z)))/len(np.unique(y))
        numeric=~self.categorical
        q75=np.quantile(self.sensitivity[numeric],.75) if numeric.any() else np.inf
        q25=np.quantile(self.sensitivity[numeric],.25) if numeric.any() else -np.inf
        self.groups=np.where(self.categorical,'categorical',np.where(self.sensitivity>q75,'sensitive',np.where(self.sensitivity<=q25,'robust','neutral')))
        self.center=np.median(A,0)
        lo,hi=np.quantile(A,[.25,.75],axis=0)
        lo10,hi90=np.quantile(A,[.1,.9],axis=0)
        sel=(self.groups=='sensitive') & self.adaptive
        self.scale=np.where(sel,hi90-lo10,hi-lo); self.scale=np.where(self.scale>1e-10,self.scale,np.where(sigma>1e-10,sigma,1.))
        self.center[self.categorical]=0; self.scale[self.categorical]=1
        T=(A-self.center)/self.scale
        self.low=T.min(0).astype('float32'); self.high=T.max(0).astype('float32')
        self.std=T.std(0).astype('float32')
        # Restrict offline continuous sensitivity study to aggregate statistics, never IDs,
        # categorical encodings, ports, packet counts, protocol flags or auxiliary labels.
        allow=r'(duration|(^|_)dur($|_)|(^|_)rate($|_)|mean|avg|std|variance|iat|jitter|jit|(^|_)min($|_)|(^|_)max($|_))'
        self.mutable=np.array([bool(re.search(allow,c)) and not bool(re.search(r'flag|count|protocol|port|header|ttl|window',c)) for c in self.columns]) & numeric & (self.std>0)
        if not self.mutable.any(): warnings.warn('No eligible continuous features for the offline robustness evaluation; interpret perturbation results as uninformative.')
        return self
    def transform(self,X):
        if set(X.columns)!=set(self.columns): raise ValueError('Feature schema differs from fitted partition')
        arr=[]
        for c in self.columns:
            typ,fill,mp=self.spec[c]
            if typ=='cat': a=X[c].astype('string').fillna(fill).astype(str).map(mp).fillna(-1).to_numpy(float)
            else: a=pd.to_numeric(X[c],errors='coerce').replace([np.inf,-np.inf],np.nan).fillna(fill).to_numpy(float)
            arr.append(a)
        A=((np.column_stack(arr)-self.center)/self.scale).astype('float32')
        if not np.isfinite(A).all(): raise ValueError('Non-finite transformed features')
        return A
    def report(self): return pd.DataFrame({'feature':self.columns,'sensitivity':self.sensitivity,'group':self.groups,'center':self.center,'scale':self.scale,'perturbable':self.mutable})

def Xof(df): return df[feature_columns(df)]
def seed_all(seed):
    import random
    random.seed(seed); np.random.seed(seed)
    import torch
    torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic=True; torch.backends.cudnn.benchmark=False

def torch_device(cfg):
    import torch
    return ('cuda' if torch.cuda.is_available() else 'cpu') if cfg.device=='auto' else cfg.device

def make_network(kind,d,k,cfg):
    import torch
    import torch.nn as nn
    if kind=='TabNet':
        from pytorch_tabnet.tab_network import TabNet
        return TabNet(input_dim=d,output_dim=k,n_d=16 if cfg.quick else 64,n_a=16 if cfg.quick else 64,
                      n_steps=3 if cfg.quick else 6,gamma=1.5,n_independent=3,n_shared=3,
                      momentum=.02,virtual_batch_size=128,mask_type='sparsemax')
    if kind=='MLP':
        return nn.Sequential(nn.Linear(d,128),nn.BatchNorm1d(128),nn.ReLU(),nn.Dropout(.2),
                             nn.Linear(128,64),nn.ReLU(),nn.Linear(64,k))
    class CNN(nn.Module):
        def __init__(self,hybrid=False):
            super().__init__(); self.hybrid=hybrid
            self.conv=nn.Sequential(nn.Conv1d(1,32,3,padding=1),nn.ReLU(),nn.Conv1d(32,64,3,padding=1),nn.ReLU())
            if hybrid=='bi':
                self.lstm=nn.LSTM(64,64,batch_first=True,bidirectional=True)
                self.attn=nn.MultiheadAttention(128,4,batch_first=True); self.head=nn.Linear(128,k)
            elif hybrid=='uni':
                self.lstm=nn.LSTM(64,64,batch_first=True)
                self.attn=nn.Sequential(nn.Linear(64,32),nn.Tanh(),nn.Linear(32,1)); self.head=nn.Linear(64,k)
            else: self.head=nn.Linear(64,k)
        def forward(self,x):
            x=self.conv(x.unsqueeze(1))
            if self.hybrid=='bi':
                x,_=self.lstm(x.transpose(1,2)); x,_=self.attn(x,x,x,need_weights=False); return self.head(x.mean(1))
            if self.hybrid=='uni':
                x,_=self.lstm(x.transpose(1,2)); w=torch.softmax(self.attn(x),dim=1); return self.head((x*w).sum(1))
            return self.head(x.mean(2))
    if kind=='CNN': return CNN()
    if kind=='CNN-BiLSTM-MHA (2025-inspired)': return CNN('bi')
    if kind=='HybridIDSNet (2026-inspired)': return CNN('uni')
    class FT(nn.Module):
        def __init__(self):
            super().__init__()
            self.w=nn.Parameter(torch.randn(d,64)*.02); self.b=nn.Parameter(torch.zeros(d,64))
            self.cls=nn.Parameter(torch.zeros(1,1,64))
            self.enc=nn.TransformerEncoder(nn.TransformerEncoderLayer(64,4,128,.1,batch_first=True,norm_first=True),2)
            self.head=nn.Sequential(nn.LayerNorm(64),nn.Linear(64,k))
        def forward(self,x):
            t=x.unsqueeze(-1)*self.w+self.b; t=torch.cat([self.cls.expand(len(x),-1,-1),t],1)
            return self.head(self.enc(t)[:,0])
    if kind=='FT-Transformer': return FT()
    raise ValueError(kind)

def logits(net,x):
    out=net(x)
    return out if not isinstance(out,tuple) else out[0]

def project_test(x,delta,prep,eps):
    """Synthetic, offline feature-space projection; no executable traffic generation."""
    import torch
    budget=torch.as_tensor(prep.std*prep.mutable*eps,device=x.device)
    low=torch.minimum(x,torch.as_tensor(prep.low,device=x.device))
    high=torch.maximum(x,torch.as_tensor(prep.high,device=x.device))
    delta=torch.maximum(torch.minimum(delta,budget),-budget)
    return torch.maximum(torch.minimum(x+delta,high),low)

def bounded_stress(net,x,y,prep,eps,mode,steps=10):
    import torch
    import torch.nn.functional as F
    if eps==0: return x.detach()
    if mode=='Gaussian':
        return project_test(x,torch.randn_like(x)*torch.as_tensor(prep.std*prep.mutable*eps,device=x.device),prep,eps).detach()
    # Offline gradient-based sensitivity benchmark on held-out feature vectors.
    # For tree and stack models the independent neural surrogate provides a transfer test.
    old=net.training; net.eval()
    adv=x.detach().clone()
    n=1 if mode=='FGSM' else steps
    step=torch.as_tensor(prep.std*prep.mutable*eps*(1 if n==1 else 2/n),device=x.device)
    for _ in range(n):
        adv=adv.detach().requires_grad_(True)
        loss=F.cross_entropy(logits(net,adv),y)
        g=torch.autograd.grad(loss,adv,only_inputs=True)[0]
        adv=project_test(x,adv.detach()-x+step*g.sign(),prep,eps)
    net.train(old)
    return adv.detach()

class Neural:
    def __init__(self,kind,k,cfg,seed,adv=False,weighted=True):
        self.kind=kind; self.k=k; self.cfg=cfg; self.seed=seed; self.adv=adv; self.weighted=weighted
    def fit(self,X,y,V,z,prep):
        import torch
        import torch.nn.functional as F
        from torch.utils.data import TensorDataset,DataLoader
        seed_all(self.seed); self.device=torch_device(self.cfg)
        self.net=make_network(self.kind,X.shape[1],self.k,self.cfg).to(self.device)
        opt=torch.optim.Adam(self.net.parameters(),lr=self.cfg.lr)
        w=compute_sample_weight('balanced',y) if self.weighted else np.ones(len(y))
        if set(np.unique(y)) != set(range(self.k)): raise ValueError('Missing class in inner training fold; increase retained rare-class support or reduce folds.')
        weights=np.array([w[y==c][0] for c in range(self.k)],dtype='float32')
        weights=torch.tensor(weights,device=self.device)
        ds=TensorDataset(torch.from_numpy(X),torch.from_numpy(y.astype('int64')))
        gen=torch.Generator().manual_seed(self.seed)
        # A singleton tail breaks BatchNorm; drop only that singleton.
        bs=min(self.cfg.batch,len(ds))
        loader=DataLoader(ds,batch_size=bs,shuffle=True,generator=gen,drop_last=(len(ds)%bs==1))
        best=np.inf; state=None; stale=0; self.history=[]
        for epoch in range(self.cfg.epochs):
            self.net.train(); total=0.; correct=0; count=0
            for a,b in loader:
                a,b=a.to(self.device),b.to(self.device); opt.zero_grad(set_to_none=True)
                if self.adv:
                    xp=bounded_stress(self.net,a,b,prep,self.cfg.train_eps,'FGSM')
                    a=self.cfg.alpha*a+(1-self.cfg.alpha)*xp
                out=self.net(a); pred=out[0] if isinstance(out,tuple) else out
                loss=F.cross_entropy(pred,b,weight=weights)
                if isinstance(out,tuple): loss=loss-1e-3*out[1]  # TabNet sparse-mask regularizer
                loss.backward(); torch.nn.utils.clip_grad_norm_(self.net.parameters(),2.); opt.step()
                total+=loss.item()*len(b); correct+=(pred.argmax(1)==b).sum().item(); count+=len(b)
            p=self.predict_proba(V)
            val_loss=float(-np.log(p[np.arange(len(z)),z].clip(1e-12)).mean())
            self.history.append({'epoch':epoch+1,'train_loss':total/count,'train_accuracy':correct/count,
                                 'validation_loss':val_loss,'validation_accuracy':accuracy_score(z,p.argmax(1))})
            if val_loss<best-1e-5:
                best=val_loss; stale=0; state=copy.deepcopy(self.net.state_dict())
            else: stale+=1
            if stale>=self.cfg.patience: break
        if state is None: raise RuntimeError('No valid neural checkpoint')
        self.net.load_state_dict(state); self.net.eval()
        return self
    def predict_proba(self,X):
        import torch
        self.net.eval()
        with torch.no_grad():
            return np.concatenate([torch.softmax(logits(self.net,torch.from_numpy(X[i:i+1024]).to(self.device)),dim=1).cpu().numpy() for i in range(0,len(X),1024)])
    def attention(self,X):
        import torch
        if self.kind!='TabNet': raise ValueError('Attention is TabNet-specific')
        self.net.eval(); items=[]
        with torch.no_grad():
            for i in range(0,len(X),1024):
                m,_=self.net.forward_masks(torch.from_numpy(X[i:i+1024]).to(self.device)); items.append(m.cpu().numpy())
        a=np.concatenate(items); return a.mean(0)

def rf(cfg,seed,meta=False,weighted=True):
    return RandomForestClassifier(n_estimators=cfg.meta_trees if meta else cfg.base_trees,
        max_depth=20 if meta else 30,min_samples_split=5,min_samples_leaf=5 if meta else 2,
        max_features='sqrt',class_weight='balanced_subsample' if weighted else None,
        bootstrap=True,n_jobs=cfg.jobs,random_state=seed)

class Pair:
    def __init__(self,cfg,seed,k,adv=True,adaptive=True,mask=True,weighted=True,tab_kind='TabNet'):
        self.cfg=cfg; self.seed=seed; self.k=k; self.adv=adv; self.adaptive=adaptive; self.use_mask=mask; self.weighted=weighted; self.kind=tab_kind
    def fit(self,X,y,V,z):
        self.prep=AdaptivePreprocessor(self.adaptive,self.seed).fit(X,y)
        a,b=self.prep.transform(X),self.prep.transform(V)
        self.tab=Neural(self.kind,self.k,self.cfg,self.seed,self.adv,self.weighted).fit(a,y,b,z,self.prep)
        self.mask=np.ones(a.shape[1],dtype='float32')
        self.importance=np.ones(a.shape[1])/a.shape[1]
        if self.kind=='TabNet':
            imp=self.tab.attention(a); self.importance=imp/(imp.sum()+1e-12)
            if self.use_mask:
                # Fixed train-only global mask: retain top 75% of features (at least one).
                inds=np.argsort(-self.importance,kind='stable')[:max(1,math.ceil(.75*a.shape[1]))]
                self.mask[:]=0; self.mask[inds]=1
        self.forest=rf(self.cfg,self.seed,weighted=self.weighted).fit(a*self.mask,y)
        return self
    def probs(self,a):
        return self.tab.predict_proba(a), self.forest.predict_proba(a*self.mask)
    def features(self,a):
        p,q=self.probs(a)
        return np.concatenate([p,q],axis=1)  # 2K probabilities, no hard-label ordinality

class ATRF:
    def __init__(self,cfg,seed,k,**opts): self.cfg=cfg; self.seed=seed; self.k=k; self.opts=opts
    def fit(self,X,y,V,z):
        cfg=self.cfg; oof=np.full((len(y),2*self.k),np.nan,dtype='float32')
        seen=np.zeros(len(y),dtype=int); self.fold_ids=np.full(len(y),-1,dtype=int)
        folds=min(cfg.folds,int(np.bincount(y).min()))
        if folds<2: raise ValueError('Too few samples per class for OOF')
        for i,(a,b) in enumerate(StratifiedKFold(folds,shuffle=True,random_state=self.seed).split(X,y)):
            # Held-out OOF fold NEVER enters inner early stopping or preprocessing.
            fit,stop=train_test_split(a,test_size=.2,stratify=y[a],random_state=self.seed+i)
            pair=Pair(cfg,self.seed+i,self.k,**self.opts).fit(X.iloc[fit],y[fit],X.iloc[stop],y[stop])
            oof[b]=pair.features(pair.prep.transform(X.iloc[b])); seen[b]+=1; self.fold_ids[b]=i
            del pair
        assert np.all(seen==1) and np.isfinite(oof).all()
        self.meta=rf(cfg,self.seed,meta=True,weighted=self.opts.get('weighted',True)).fit(oof,y)
        self.pair=Pair(cfg,self.seed,self.k,**self.opts).fit(X,y,V,z)
        self.prep=self.pair.prep
        self.oof=oof
        # Fixed OOF-trained meta-RF is nonlinear fusion, not invented scalar weights.
        # Averaging is included as a separate no-meta ablation.
        return self
    def predict_proba(self,X,average=False):
        p,q=self.pair.probs(X)
        return .5*(p+q) if average else self.meta.predict_proba(np.concatenate([p,q],axis=1))
    def uncertainty(self,X):
        p,q=self.pair.probs(X); h=self.meta.predict_proba(np.concatenate([p,q],axis=1))
        return 1-h.max(1), .5*np.abs(p-q).sum(1)

def metrics(y,p,k):
    assert p.shape==(len(y),k) and np.all(np.isfinite(p)) and np.allclose(p.sum(1),1,atol=1e-4),'Invalid probability matrix'
    pred=p.argmax(1)
    pr,re_,f,_=precision_recall_fscore_support(y,pred,labels=np.arange(k),average='macro',zero_division=0)
    wp,wr,wf,_=precision_recall_fscore_support(y,pred,labels=np.arange(k),average='weighted',zero_division=0)
    ap=[]; auc=[]
    for c in range(k):
        z=(y==c).astype(int)
        if 0<z.sum()<len(z): ap.append(average_precision_score(z,p[:,c])); auc.append(roc_auc_score(z,p[:,c]))
    return {'accuracy':accuracy_score(y,pred),'precision_macro':pr,'recall_macro':re_,'f1_macro':f,
            'precision_weighted':wp,'recall_weighted':wr,'f1_weighted':wf,
            'macro_ap':float(np.mean(ap)) if ap else np.nan,'macro_roc_auc':float(np.mean(auc)) if auc else np.nan,
            'ap_auc_valid_classes':len(ap),'n':len(y)}

def plots_and_audit(y,p,names,out,prefix='ATRF'):
    pred=p.argmax(1); k=len(names); cm=confusion_matrix(y,pred,labels=np.arange(k))
    support=np.bincount(y,minlength=k); assert cm.sum()==len(y) and np.array_equal(cm.sum(1),support)
    pd.DataFrame(cm,index=names,columns=names).to_csv(out/f'{prefix}_confusion_matrix.csv')
    pr,re_,f,_=precision_recall_fscore_support(y,pred,labels=np.arange(k),zero_division=0)
    rows=[]
    for c,name in enumerate(names):
        z=(y==c).astype(int); valid=0<z.sum()<len(z)
        rows.append({'class':name,'support':support[c],'correct':cm[c,c],'precision':pr[c],'recall':re_[c],
                     'f1':f[c],'average_precision':average_precision_score(z,p[:,c]) if valid else np.nan,
                     'roc_auc':roc_auc_score(z,p[:,c]) if valid else np.nan})
    pd.DataFrame(rows).to_csv(out/f'{prefix}_class_metrics.csv',index=False)
    fig,ax=plt.subplots(figsize=(max(7,k*.65),max(6,k*.6)))
    im=ax.imshow(cm,cmap='Blues'); fig.colorbar(im,ax=ax)
    ax.set(xticks=range(k),yticks=range(k),xticklabels=names,yticklabels=names,xlabel='Predicted class',ylabel='True class',title=f'Held-out test confusion matrix (n={len(y):,})')
    plt.setp(ax.get_xticklabels(),rotation=45,ha='right')
    if k<=18:
        for i in range(k):
            for j in range(k): ax.text(j,i,str(cm[i,j]),ha='center',va='center',fontsize=8,color='white' if cm[i,j]>cm.max()/2 else 'black')
    fig.tight_layout(); fig.savefig(out/f'{prefix}_confusion_matrix.png',dpi=200); plt.close(fig)
    roc,axr=plt.subplots(figsize=(8,6)); prfig,axp=plt.subplots(figsize=(8,6))
    for c,name in enumerate(names):
        z=(y==c).astype(int)
        if not 0<z.sum()<len(z): continue
        fpr,tpr,_=roc_curve(z,p[:,c]); precision,recall,_=precision_recall_curve(z,p[:,c])
        axr.plot(fpr,tpr,label=f'{name}: {roc_auc_score(z,p[:,c]):.3f}')
        axp.plot(recall,precision,label=f'{name}: {average_precision_score(z,p[:,c]):.3f}')
    axr.plot([0,1],[0,1],'--',color='grey'); axr.set(xlabel='False positive rate',ylabel='True positive rate',title='One-vs-rest ROC')
    axp.set(xlabel='Recall',ylabel='Precision',title='One-vs-rest precision–recall (AP in legend)')
    for fig,ax,suffix in [(roc,axr,'ROC'),(prfig,axp,'PR')]:
        ax.legend(fontsize=7,loc='best',ncol=2 if k>12 else 1); fig.tight_layout(); fig.savefig(out/f'{prefix}_{suffix}.png',dpi=200); plt.close(fig)

def build_baselines(X,y,V,z,prep,cfg,seed,k):
    from xgboost import XGBClassifier
    from lightgbm import LGBMClassifier
    w=compute_sample_weight('balanced',y)
    models={'RF':rf(cfg,seed).fit(X,y)}
    models['XGBoost']=XGBClassifier(n_estimators=80 if cfg.quick else 300,max_depth=6,learning_rate=.05,
        tree_method='hist',objective='multi:softprob' if k>2 else 'binary:logistic',
        eval_metric='mlogloss' if k>2 else 'logloss',n_jobs=cfg.jobs,random_state=seed).fit(X,y,sample_weight=w)
    models['LightGBM']=LGBMClassifier(n_estimators=80 if cfg.quick else 300,learning_rate=.05,num_leaves=31,
        verbosity=-1,n_jobs=cfg.jobs,random_state=seed).fit(X,y,sample_weight=w)
    models['SVM-linear']=CalibratedClassifierCV(LinearSVC(C=1,class_weight='balanced',dual='auto',random_state=seed,max_iter=5000),cv=3).fit(X,y)
    for name in ('MLP','CNN','CNN-BiLSTM-MHA (2025-inspired)','HybridIDSNet (2026-inspired)','FT-Transformer'):
        models[name]=Neural(name,k,cfg,seed,False,True).fit(X,y,V,z,prep)
    return models

def stress_matrix(surrogate,A,y,prep,eps,mode,cfg,seed):
    import torch
    seed_all(seed); out=[]
    for i in range(0,len(A),1024):
        a=torch.from_numpy(A[i:i+1024]).to(surrogate.device)
        b=torch.from_numpy(y[i:i+1024].astype('int64')).to(surrogate.device)
        p=bounded_stress(surrogate.net,a,b,prep,eps,mode,cfg.pgd_steps)
        out.append(p.cpu().numpy())
    z=np.concatenate(out); budget=eps*prep.std*prep.mutable
    assert np.allclose(z[:,~prep.mutable],A[:,~prep.mutable])
    assert np.all(np.abs(z-A)<=budget+1e-4*(1+np.abs(A)))
    return z

def save_history(model,out):
    h=pd.DataFrame(model.pair.tab.history); h.to_csv(out/'TabNet_learning_curve.csv',index=False)
    fig,axes=plt.subplots(1,2,figsize=(11,4))
    for ax,metric in zip(axes,['loss','accuracy']):
        for name in ('train','validation'): ax.plot(h.epoch,h[f'{name}_{metric}'],label=name)
        ax.set(xlabel='Epoch',ylabel=metric); ax.legend()
    fig.tight_layout(); fig.savefig(out/'TabNet_learning_curve.png',dpi=180); plt.close(fig)

def summary_table(rows,out,groups):
    d=pd.DataFrame(rows); d.to_csv(out/'runs.csv',index=False)
    cols=['accuracy','precision_macro','recall_macro','f1_macro','precision_weighted','recall_weighted','f1_weighted','macro_ap','macro_roc_auc']
    if 'attack_success_rate' in d: cols+=['attack_success_rate','accuracy_drop']
    s=d.groupby(groups,dropna=False)[cols].agg(['mean','std','count'])
    s.columns=['_'.join(c) for c in s.columns]; s.reset_index().to_csv(out/'summary_mean_sd.csv',index=False)
    fmt={}
    for c in cols:
        m=s[c+'_mean']; sd=s[c+'_std']; fmt[c]=[f'{a:.4f} ± {b:.4f}' if np.isfinite(a) and np.isfinite(b) else (f'{a:.4f} (SD NA)' if np.isfinite(a) else 'NA') for a,b in zip(m,sd)]
    pd.DataFrame(fmt,index=s.index).reset_index().to_csv(out/'paper_table_mean_sd.csv',index=False)

def mcnemar(y,proposed,preds,out):
    rows=[]
    for name,p in preds.items():
        if name=='ATRF-Net': continue
        a=(proposed.argmax(1)==y); b=(p.argmax(1)==y)
        n01=int((~a&b).sum()); n10=int((a&~b).sum()); n=n01+n10
        rows.append({'model':name,'ATRF_wrong_other_correct':n01,'ATRF_correct_other_wrong':n10,
                     'p_exact':binomtest(min(n01,n10),n,.5).pvalue if n else 1.})
    df=pd.DataFrame(rows).sort_values('p_exact').reset_index(drop=True)
    if len(df):
        df['p_holm']=np.minimum(1,np.maximum.accumulate(df.p_exact.to_numpy()*(len(df)-np.arange(len(df)))))
    df.to_csv(out/'paired_mcnemar_first_seed.csv',index=False)

def run_benchmark(name,tr,v,t,cfg,full=True,check_hash_overlap=True):
    out=Path(cfg.output)/name; out.mkdir(parents=True,exist_ok=True)
    (out/'benchmark_config.json').write_text(json.dumps(asdict(cfg),indent=2))
    counts=check_split(tr,v,t,out,check_hash_overlap); print(name,counts.to_string(),flush=True)
    enc=LabelEncoder().fit(tr['__label']); names=enc.classes_; k=len(names)
    for part in (v,t):
        if not set(part['__label']).issubset(set(names)): raise ValueError('Closed-set evaluation has test-only labels; use temporal/unknown binary protocol instead.')
    X,V,T=map(Xof,(tr,v,t)); y,z,u=[enc.transform(a['__label']) for a in (tr,v,t)]
    clean=[]; robust=[]; abl=[]; abl_stress=[]
    for seed in cfg.seeds:
        sd=out/f'seed_{seed}'; sd.mkdir(exist_ok=True)
        print(f'{name} | seed {seed}: ATRF OOF',flush=True)
        main=ATRF(cfg,seed,k).fit(X,y,V,z)
        prep=main.prep; A,B,C=map(prep.transform,(X,V,T))
        p=main.predict_proba(C); predictions={'ATRF-Net':p}
        clean.append(dict(dataset=name,seed=seed,model='ATRF-Net',**metrics(u,p,k)))
        prep.report().assign(attention_importance=main.pair.importance,selected=main.pair.mask.astype(bool)).to_csv(sd/'feature_sensitivity_attention.csv',index=False)
        meta_names=[f'{base}_{c}' for base in ('TabNet','RF') for c in names]
        pd.DataFrame(main.oof,columns=meta_names).assign(fold=main.fold_ids,true_label=enc.inverse_transform(y),feature_hash=hashes(tr)).to_csv(sd/'oof_meta_features.csv',index=False)
        pd.DataFrame({'meta_feature':meta_names,'RF_impurity_importance':main.meta.feature_importances_}).to_csv(sd/'meta_feature_importance.csv',index=False)
        pd.DataFrame({'class':names,'train_support':np.bincount(y,minlength=k),'weight_N_over_Knc':len(y)/(k*np.bincount(y,minlength=k))}).to_csv(sd/'class_weights.csv',index=False)
        save_history(main,sd); plots_and_audit(u,p,names,sd)
        vv=main.predict_proba(B); threshold=float(np.quantile(1-vv.max(1),.95))
        unc,dis=main.uncertainty(C)
        pd.DataFrame({'true':enc.inverse_transform(u),'predicted':enc.inverse_transform(p.argmax(1)),
                      'confidence':p.max(1),'uncertainty':unc,'base_disagreement':dis,'alert':unc>threshold}).to_csv(sd/'test_predictions.csv',index=False)
        (sd/'uncertainty_threshold.json').write_text(json.dumps({'validation_quantile':.95,'threshold':threshold},indent=2))
        if full:
            print(f'{name} | seed {seed}: baselines',flush=True)
            models=build_baselines(A,y,B,z,prep,cfg,seed,k)
            for key,m in models.items():
                predictions[key]=m.predict_proba(C); clean.append(dict(dataset=name,seed=seed,model=key,**metrics(u,predictions[key],k)))
            tab,base=main.pair.probs(C)
            predictions['TabNet (adversarial)']=tab
            clean.append(dict(dataset=name,seed=seed,model='TabNet (adversarial)',**metrics(u,tab,k)))
            if seed==cfg.seeds[0]: mcnemar(u,p,predictions,sd)
            # Identical held-out feature vectors from one independent clean-trained surrogate.
            surrogate=Neural('MLP',k,cfg,seed+1777,False,True).fit(A,y,B,z,prep)
            ids=np.arange(len(u))
            if cfg.robustness_cap and len(ids)>cfg.robustness_cap:
                ids=np.sort(np.random.default_rng(cfg.split_seed).choice(ids,cfg.robustness_cap,replace=False))
            Cr,ur=C[ids],u[ids]
            pd.DataFrame({'test_row':ids,'true':enc.inverse_transform(ur)}).to_csv(sd/'stress_test_subset.csv',index=False)
            fixed_eps=.1
            fixed_stress=stress_matrix(surrogate,Cr,ur,prep,fixed_eps,'PGD',cfg,seed+888)
            tp,rp=main.pair.probs(fixed_stress)
            for key,pp,ps in [('Full ATRF-Net',p,main.predict_proba(fixed_stress)),
                              ('TabNet only (adversarial)',tab,tp),('Selected RF only',base,rp),
                              ('Equal probability average (no meta-RF)',(tab+base)/2,(tp+rp)/2)]:
                abl.append(dict(dataset=name,seed=seed,model=key,**metrics(u,pp,k)))
                abl_stress.append(dict(dataset=name,seed=seed,model=key,epsilon=fixed_eps,**metrics(ur,ps,k)))
            for label,opts in [('No adaptive scaling',{'adaptive':False}),('No adversarial training',{'adv':False}),
                               ('No RF feature mask',{'mask':False}),('MLP replaces TabNet attention',{'tab_kind':'MLP','mask':False}),
                               ('No class weighting',{'weighted':False})]:
                print(f'{name} | seed {seed}: {label}',flush=True)
                ab=ATRF(cfg,seed,k,**opts).fit(X,y,V,z)
                pp=ab.predict_proba(ab.prep.transform(T))
                abl.append(dict(dataset=name,seed=seed,model=label,**metrics(u,pp,k)))
                # Same underlying numeric perturbation: inverse main scaling, apply ablation scaling.
                assert ab.prep.columns==prep.columns and np.array_equal(ab.prep.categorical,prep.categorical)
                canonical=fixed_stress.astype('float64')*prep.scale+prep.center
                ab_stress=((canonical-ab.prep.center)/ab.prep.scale).astype('float32')
                ps=ab.predict_proba(ab_stress)
                abl_stress.append(dict(dataset=name,seed=seed,model=label,epsilon=fixed_eps,**metrics(ur,ps,k)))
                del ab
            funcs={'ATRF-Net':main.predict_proba,**{n:m.predict_proba for n,m in models.items()},
                   'TabNet (adversarial)':main.pair.tab.predict_proba}
            clean_subset={n:f(Cr) for n,f in funcs.items()}
            for cond in ('Gaussian','FGSM','PGD'):
                for eps in (0.,*cfg.epsilons):
                    stress=stress_matrix(surrogate,Cr,ur,prep,eps,cond,cfg,seed+888)
                    for key,f in funcs.items():
                        pp=f(stress); cp=clean_subset[key]; ok=cp.argmax(1)==ur
                        asr=float((pp.argmax(1)[ok]!=ur[ok]).mean()) if ok.any() else np.nan
                        robust.append(dict(dataset=name,seed=seed,model=key,condition=cond,epsilon=eps,
                            threat='Gaussian random' if cond=='Gaussian' else 'MLP surrogate transfer (not white-box)',
                            attack_success_rate=asr,accuracy_drop=accuracy_score(ur,cp.argmax(1))-accuracy_score(ur,pp.argmax(1)),
                            clean_correct_n=int(ok.sum()),**metrics(ur,pp,k)))
            for cond in ('FGSM','PGD'):
                for eps in (0.,*cfg.epsilons):
                    stress=stress_matrix(main.pair.tab,Cr,ur,prep,eps,cond,cfg,seed+999)
                    for key,f in [('TabNet (adversarial)',main.pair.tab.predict_proba),('ATRF-Net',main.predict_proba)]:
                        pp=f(stress); cp=f(Cr); ok=cp.argmax(1)==ur
                        robust.append(dict(dataset=name,seed=seed,model=key,condition=cond,epsilon=eps,
                            threat='TabNet white-box' if key.startswith('TabNet') else 'TabNet-component transfer; not full-stack white-box',
                            attack_success_rate=float((pp.argmax(1)[ok]!=ur[ok]).mean()) if ok.any() else np.nan,
                            accuracy_drop=accuracy_score(ur,cp.argmax(1))-accuracy_score(ur,pp.argmax(1)),
                            clean_correct_n=int(ok.sum()),**metrics(ur,pp,k)))
            for sub,rows,groups in [('ablation',abl,['dataset','model']),('ablation_robustness',abl_stress,['dataset','model','epsilon']),('robustness',robust,['dataset','model','condition','epsilon','threat'])]:
                dest=out/sub; dest.mkdir(exist_ok=True); summary_table(rows,dest,groups)
        dest=out/'clean'; dest.mkdir(exist_ok=True); summary_table(clean,dest,['dataset','model'])
    if full and robust:
        d=pd.DataFrame(robust); d=d[d.threat.isin(['MLP surrogate transfer (not white-box)','Gaussian random'])]
        for condition in d.condition.unique():
            fig,ax=plt.subplots(figsize=(8,5))
            for model,g in d[d.condition==condition].groupby('model'):
                s=g.groupby('epsilon').accuracy.agg(['mean','std']); ax.plot(s.index,s['mean'],marker='o',label=model)
                if len(cfg.seeds)>1: ax.fill_between(s.index.to_numpy(),(s['mean']-s['std']).to_numpy(),(s['mean']+s['std']).to_numpy(),alpha=.08)
            ax.set(xlabel='Budget (training standard deviations)',ylabel='Test accuracy',title=f'{condition}: identical held-out perturbations')
            ax.legend(fontsize=7,ncol=2); fig.tight_layout(); fig.savefig(out/f'{condition}_robustness.png',dpi=180); plt.close(fig)
    return out

def binary_frame(df):
    df=df.copy(); df['__label']=binary_labels(df['__label']); return df

def unknown_family(name,splits,cfg,family):
    """Leave-one-family-out: assess attack/benign detection, not unknown family naming."""
    out=Path(cfg.output)/name/'unseen'/re.sub(r'[^a-z0-9]+','_',family.lower()); out.mkdir(parents=True,exist_ok=True)
    tr,v,te=splits
    if family=='Benign' or family not in set(te['__label']): raise ValueError(f'Held-out attack family {family!r} is absent in the fixed test partition.')
    tr=tr[tr['__label']!=family].copy()
    v=v[v['__label']!=family].copy()
    t=te[te['__label'].isin(['Benign',family])].copy()
    # Neither the held-out family nor its labels are supplied to training or validation.
    assert family not in set(tr['__label']) and family not in set(v['__label'])
    tr,v,t=map(binary_frame,(tr,v,t)); check_split(tr,v,t,out)
    enc=LabelEncoder().fit(tr['__label']); X,V,T=map(Xof,(tr,v,t)); y,z,u=[enc.transform(a['__label']) for a in (tr,v,t)]
    idx_attack=int(enc.transform(['Attack'])[0]); rows=[]
    for seed in cfg.seeds:
        m=ATRF(cfg,seed,2).fit(X,y,V,z)
        p=m.predict_proba(m.prep.transform(T)); pred=p.argmax(1); hit=pred==idx_attack
        mask=u==idx_attack
        rows.append(dict(dataset=name,held_out_family=family,seed=seed,
                         unseen_attack_detection_rate=float(hit[mask].mean()),
                         benign_false_positive_rate=float(hit[~mask].mean()),unseen_n=int(mask.sum()),benign_n=int((~mask).sum()),**metrics(u,p,2)))
    summary_table(rows,out,['dataset','held_out_family'])
    pd.DataFrame(rows).groupby(['dataset','held_out_family'])[['unseen_attack_detection_rate','benign_false_positive_rate']].agg(['mean','std']).to_csv(out/'unseen_rates_mean_sd.csv')
    return rows

def temporal_cic(df,cfg):
    # Chronological capture-day proxy for public CICIDS2017 CSVs; binary test includes attacks absent in early days.
    day=df['__source'].str.lower().str.extract(r'(monday|tuesday|wednesday|thursday|friday)',expand=False)
    if day.isna().any(): raise ValueError('Temporal CICIDS2017 audit needs original weekday filenames (not merged CSV).')
    tr=df[day.isin(['monday','tuesday','wednesday'])]; v=df[day=='thursday']; t=df[day=='friday']
    if not min(map(len,(tr,v,t))): raise ValueError('Missing one of the required weekday partitions.')
    return run_benchmark('cicids2017_temporal_binary',*map(binary_frame,(tr,v,t)),cfg,full=False)

def harmonize(df,kind):
    """Small direction-invariant feature intersection for exploratory source-only transfer."""
    if kind=='unsw':
        cols={'dur','spkts','dpkts','sbytes','dbytes'}
        if not cols.issubset(df.columns): raise ValueError('Official UNSW CSV feature names are required for harmonization.')
        dur=pd.to_numeric(df.dur,errors='coerce')
        packets=pd.to_numeric(df.spkts,errors='coerce')+pd.to_numeric(df.dpkts,errors='coerce')
        bytes_=pd.to_numeric(df.sbytes,errors='coerce')+pd.to_numeric(df.dbytes,errors='coerce')
    else:
        def pick(*names):
            for c in names:
                if c in df: return pd.to_numeric(df[c],errors='coerce')
            raise ValueError(f'Missing CIC feature among {names}')
        dur=pick('flow_duration')/1e6
        packets=pick('total_fwd_packets','tot_fwd_pkts')+pick('total_backward_packets','total_bwd_packets','tot_bwd_pkts')
        bytes_=pick('total_length_of_fwd_packets','totlen_fwd_pkts')+pick('total_length_of_bwd_packets','totlen_bwd_pkts')
    return pd.DataFrame({'duration_seconds':dur,'total_packets':packets,'total_bytes':bytes_,
                         '__label':binary_labels(df['__label']),'__source':df['__source']}).reset_index(drop=True)

def transfer(source_splits,target_splits,cfg,source_kind,target_kind):
    tr,v,_=source_splits; _,_,t=target_splits
    # Only source data are allowed to fit all preprocessing and models. No target tuning.
    tr,v,t=[harmonize(x,k) for x,k in [(tr,source_kind),(v,source_kind),(t,target_kind)]]
    out=Path(cfg.output)/f'transfer_{source_kind}_to_{target_kind}'; out.mkdir(parents=True,exist_ok=True)
    # Do not deduplicate the coarse 3-feature projection: equal projections can be
    # distinct raw flows in independent capture domains. Audit overlap only.
    return run_benchmark(out.name,tr,v,t,cfg,full=False,check_hash_overlap=False)

def smoke_test():
    # Lightweight executable audit with synthetic CSV-like data, no Torch and no benchmark scores.
    r=np.random.default_rng(42); n=300
    d=pd.DataFrame({'duration':r.random(n),'value':r.normal(size=n),'protocol':np.where(r.random(n)>.5,'tcp','udp'),
                    'label':np.repeat(['Normal','Generic','Worms'],n//3),'id':range(n),'attack_cat':np.repeat(['Normal','Generic','Worms'],n//3)})
    d=strip_data(d,'original','synthetic.csv'); assert 'label' not in d and 'id' not in d and 'attack_cat' not in d
    d,_=deduplicate(d); tr,v,t=split_stratified(d,42)
    assert len(tr)+len(v)+len(t)==len(d)
    assert not (set(hashes(tr))&set(hashes(v)) or set(hashes(tr))&set(hashes(t)) or set(hashes(v))&set(hashes(t)))
    e=LabelEncoder().fit(tr['__label']); y=e.transform(tr['__label']); u=e.transform(t['__label'])
    prep=AdaptivePreprocessor().fit(Xof(tr),y); A=prep.transform(Xof(tr)); C=prep.transform(Xof(t))
    new=Xof(t).copy(); new['protocol']='never_seen'; assert np.all(prep.transform(new)[:,prep.columns.index('protocol')]==-1)
    assert not prep.mutable[prep.columns.index('protocol')]
    changed=Xof(t).copy(); changed['duration']=99999.; prep.transform(changed); assert prep.center[0]<1
    p=RandomForestClassifier(n_estimators=5,random_state=42).fit(A,y).predict_proba(C)
    assert metrics(u,p,3)['n']==len(t)
    assert np.array_equal(confusion_matrix(u,p.argmax(1),labels=np.arange(3)).sum(1),np.bincount(u,minlength=3))
    print('PASS: split, label leakage exclusion, unknown category, train-only transforms, confusion support, metric audit (synthetic only).')

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--original'); p.add_argument('--unsw-train'); p.add_argument('--unsw-test')
    p.add_argument('--cicids2017'); p.add_argument('--ciciot2023'); p.add_argument('--output',default='results')
    p.add_argument('--cap',type=int,default=300000,help='Uniform sample cap per large CIC dataset plus rare-class reserve; 0=full data')
    p.add_argument('--seeds',nargs='+',type=int,default=[42,123,2026]); p.add_argument('--folds',type=int,default=5)
    p.add_argument('--epochs',type=int,default=100); p.add_argument('--jobs',type=int,default=2)
    p.add_argument('--robustness-cap',type=int,default=0); p.add_argument('--device',default='auto')
    p.add_argument('--temporal',action='store_true'); p.add_argument('--cross-dataset',action='store_true')
    p.add_argument('--unseen',nargs='*',help='Pre-specified dataset:family entries e.g. unsw:worms cicids2017:bot ciciot2023:mirai')
    p.add_argument('--quick',action='store_true'); p.add_argument('--smoke-test',action='store_true')
    args=p.parse_args()
    if args.smoke_test: smoke_test(); return
    cfg=Config(output=args.output,seeds=tuple(args.seeds),folds=args.folds,epochs=args.epochs,jobs=args.jobs,
               cap=args.cap,device=args.device,robustness_cap=args.robustness_cap,quick=args.quick)
    if args.quick: cfg=replace(cfg,epochs=2,folds=2,base_trees=12,meta_trees=12,patience=2,seeds=(42,),epsilons=(.1,),pgd_steps=2,robustness_cap=500)
    if not any([args.original,args.unsw_train,args.cicids2017,args.ciciot2023]): p.error('Provide at least one dataset path.')
    if bool(args.unsw_train)!=bool(args.unsw_test): p.error('Supply both official UNSW paths.')
    import platform, importlib.metadata
    out=Path(cfg.output); out.mkdir(parents=True,exist_ok=True)
    versions={x:importlib.metadata.version(x) for x in ('numpy','pandas','scikit-learn','scipy','torch','pytorch-tabnet','xgboost','lightgbm')}
    (out/'run_config.json').write_text(json.dumps({'config':asdict(cfg),'args':vars(args),'python':platform.python_version(),'versions':versions,'device':torch_device(cfg)},indent=2))
    registry={}; splits={}
    for name,path in [('original',args.original),('cicids2017',args.cicids2017),('ciciot2023',args.ciciot2023)]:
        if not path: continue
        raw,a=read_dataset(path,name,0 if name=='original' else cfg.cap,cfg.split_seed); clean,b=deduplicate(raw)
        registry[name]=clean; splits[name]=split_stratified(clean,cfg.split_seed)
        dest=out/name; dest.mkdir(exist_ok=True)
        (dest/'dataset_audit.json').write_text(json.dumps({'read':a,'deduplication':b,'retained_class_counts':clean['__label'].value_counts().to_dict()},indent=2))
        run_benchmark(name,*splits[name],cfg)
    if args.unsw_train:
        raw,a=read_dataset(args.unsw_train,'unsw',0,cfg.split_seed); test,b=read_dataset(args.unsw_test,'unsw',0,cfg.split_seed)
        ss,audit=official_split(raw,test,cfg.split_seed); splits['unsw']=ss
        registry['unsw'],_=deduplicate(pd.concat(ss,ignore_index=True))
        dest=out/'unsw'; dest.mkdir(exist_ok=True)
        (dest/'dataset_audit.json').write_text(json.dumps({'training_file':a,'testing_file':b,'partition_audit':audit},indent=2))
        run_benchmark('unsw',*ss,cfg)
    if args.unseen is not None:
        for item in args.unseen:
            name,family=item.split(':',1)
            if name not in registry: raise ValueError(f'Unseen dataset {name} not loaded')
            unknown_family(name,splits[name],cfg,clean_label(family))
    if args.temporal:
        if 'cicids2017' not in registry: raise ValueError('--temporal requires CICIDS2017')
        temporal_cic(registry['cicids2017'],cfg)
    if args.cross_dataset:
        if not {'unsw','cicids2017'}.issubset(splits): raise ValueError('--cross-dataset requires official UNSW and CICIDS2017')
        for s,t in [('unsw','cicids2017'),('cicids2017','unsw')]: transfer(splits[s],splits[t],cfg,s,t)
    print(f'Finished. Results in {out.resolve()}. Do not reuse earlier manuscript numbers.')

if __name__=='__main__': main()
