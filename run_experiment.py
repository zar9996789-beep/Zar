from pathlib import Path
import sys, urllib.request, json, time
ROOT=Path(__file__).resolve().parent if '__file__' in globals() else Path.cwd()
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder,StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier,IsolationForest
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score,precision_score,recall_score,f1_score,confusion_matrix

DATA_DIR=ROOT/'data'
DATA_DIR.mkdir(exist_ok=True)
URLS={
 'UNSW_NB15_training-set.csv':'https://raw.githubusercontent.com/tichill/UNSW_DATA/master/UNSW_NB15_training-set.csv',
 'UNSW_NB15_testing-set.csv':'https://raw.githubusercontent.com/tichill/UNSW_DATA/master/UNSW_NB15_testing-set.csv',
}
for filename,url in URLS.items():
 p=DATA_DIR/filename
 if not p.exists() or p.stat().st_size<1000:
  if not p.exists() or p.stat().st_size<1000:
   print(f'Downloading {filename}'); urllib.request.urlretrieve(url,p)

# The mirror's file names are reversed by partition size. The official dataset page
# specifies 175,341 training rows and 82,332 test rows; identify partitions by count.
files=[pd.read_csv(DATA_DIR/name) for name in URLS]
train_df=next(x for x in files if len(x)==175341)
test_df=next(x for x in files if len(x)==82332)
assert len(train_df)==175341 and len(test_df)==82332
TARGET='label'
y=train_df[TARGET].astype(int).to_numpy()
y_test=test_df[TARGET].astype(int).to_numpy()
feature_cols=[c for c in train_df.columns if c not in {'id','attack_cat',TARGET}]
cat_cols=[c for c in ['proto','service','state'] if c in feature_cols]
num_cols=[c for c in feature_cols if c not in cat_cols]
X=train_df[feature_cols].copy(); X_test=test_df[feature_cols].copy()
X_fit,X_val,y_fit,y_val=train_test_split(X,y,test_size=0.20,random_state=42,stratify=y)
pre=ColumnTransformer([
 ('numeric',Pipeline([('imputer',SimpleImputer(strategy='median')),('scale',StandardScaler())]),num_cols),
 ('categorical',Pipeline([('imputer',SimpleImputer(strategy='most_frequent')),('onehot',OneHotEncoder(handle_unknown='ignore'))]),cat_cols),
],sparse_threshold=0.3)
X_fit_t=pre.fit_transform(X_fit); X_val_t=pre.transform(X_val); X_test_t=pre.transform(X_test)

# Tune the score threshold using normal-only validation scores to target <=5% FPR.
def threshold_at_fpr(scores,labels,target=0.05):
 normals=np.sort(np.asarray(scores)[np.asarray(labels)==0])
 k=max(1,int(np.floor(target*len(normals))))
 return float(normals[-k])
def metrics(name,y_true,pred,threshold=None):
 tn,fp,fn,tp=confusion_matrix(y_true,pred,labels=[0,1]).ravel()
 return {'model':name,'threshold':threshold,'accuracy':accuracy_score(y_true,pred),
  'precision_attack':precision_score(y_true,pred,zero_division=0),
  'recall_attack':recall_score(y_true,pred,zero_division=0),
  'f1_attack':f1_score(y_true,pred,zero_division=0),
  'false_positive_rate':fp/(fp+tn) if fp+tn else 0,
  'tn':int(tn),'fp':int(fp),'fn':int(fn),'tp':int(tp)}

results=[]; predictions={}; thresholds={}
# Majority baseline is intentionally a simple reference, not an alert policy.
majority=int(np.bincount(y_fit).argmax())
predictions['Majority baseline']=np.full(len(y_test),majority,dtype=int)
results.append(metrics('Majority baseline',y_test,predictions['Majority baseline']))

models={
 'Logistic Regression':LogisticRegression(class_weight='balanced',solver='liblinear',max_iter=300,random_state=42),
 'Random Forest':RandomForestClassifier(n_estimators=100,max_depth=20,min_samples_leaf=2,
   class_weight='balanced_subsample',n_jobs=-1,random_state=42),
}
for name,model in models.items():
 t=time.time(); model.fit(X_fit_t,y_fit); print(name,'fit seconds',round(time.time()-t,1),flush=True)
 val_scores=model.predict_proba(X_val_t)[:,1]
 th=threshold_at_fpr(val_scores,y_val,0.05)
 test_scores=model.predict_proba(X_test_t)[:,1]
 pred=(test_scores>th).astype(int)
 thresholds[name]=th; predictions[name]=pred; results.append(metrics(name,y_test,pred,th))

# Isolation Forest is trained only on benign fit rows; it is an unsupervised comparator.
normal_fit=X_fit_t[y_fit==0]
iso=IsolationForest(n_estimators=100,max_samples=512,contamination='auto',n_jobs=-1,random_state=42)
t=time.time(); iso.fit(normal_fit); print('Isolation Forest fit seconds',round(time.time()-t,1),flush=True)
val_scores=-iso.score_samples(X_val_t); th=threshold_at_fpr(val_scores,y_val,0.05)
test_scores=-iso.score_samples(X_test_t); pred=(test_scores>th).astype(int)
thresholds['Isolation Forest']=th; predictions['Isolation Forest']=pred
results.append(metrics('Isolation Forest',y_test,pred,th))

out={'dataset':'UNSW-NB15','training_rows':len(train_df),'validation_rows':len(y_val),'test_rows':len(test_df),
 'positive_label':'attack (1)','negative_label':'normal (0)','features_used':feature_cols,
 'threshold_target_fpr':0.05,'thresholds':thresholds,'metrics':results,
 'preprocessing':'Median imputation and StandardScaler for numeric features; most-frequent imputation and one-hot encoding for categorical features; id and attack_cat excluded.',
 'split':'Official training partition split 80/20 stratified (random_state=42); published test partition held out unchanged.',
 'models':'Majority baseline; Logistic Regression; Random Forest (100 trees, depth 20, min leaf 2); Isolation Forest (fit on benign training rows only).'}
(ROOT/'results.json').write_text(json.dumps(out,indent=2))
print(json.dumps(out,indent=2),flush=True)

# Draw the confusion matrices using Pillow so no plotting dependency is required.
W,H=1900,560
canvas=Image.new('RGB',(W,H),'white'); draw=ImageDraw.Draw(canvas)
try: font=ImageFont.truetype('arial.ttf',22); small=ImageFont.truetype('arial.ttf',18); titlefont=ImageFont.truetype('arial.ttf',26)
except OSError: font=small=titlefont=ImageFont.load_default()
for panel,name in enumerate(['Majority baseline','Logistic Regression','Random Forest','Isolation Forest']):
 x0=20+panel*470; draw.text((x0+70,22),name,font=titlefont,fill='black')
 cm=confusion_matrix(y_test,predictions[name],labels=[0,1]); maxv=max(cm.max(),1)
 draw.text((x0,110),'Actual',font=small,fill='black'); draw.text((x0+170,78),'Predicted',font=small,fill='black')
 draw.text((x0+170,110),'Normal',font=small,fill='black'); draw.text((x0+310,110),'Attack',font=small,fill='black')
 for i,actual in enumerate(['Normal','Attack']):
  y0=155+i*150; draw.text((x0,y0+46),actual,font=small,fill='black')
  for j in range(2):
   xx=x0+145+j*140; val=int(cm[i,j]); shade=245-int(150*val/maxv)
   draw.rectangle((xx,y0,xx+130,y0+120),fill=(shade,shade+min(0,255-shade),255),outline='gray',width=2)
   draw.text((xx+28,y0+42),f'{val:,}',font=font,fill='black')
canvas.save(ROOT/'confusion_matrices.png')
print('Saved confusion_matrices.png')



