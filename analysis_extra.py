from pathlib import Path
import sys,importlib,json
import numpy as np,pandas as pd,matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
w=Path(__file__).resolve().parent;root=w;a,b,c,d=[root/('第'+i+'次作业') for i in '一二三四'];sys.path.insert(0,str(a));tr=importlib.import_module('03_train');from features import build_matrix
plt.rcParams.update({'font.sans-serif':['Microsoft YaHei'],'axes.unicode_minus':False,'axes.spines.top':False,'axes.spines.right':False,'font.size':11})
def save(name):plt.savefig(w/(name+'.png'),dpi=185,bbox_inches='tight');plt.close()
f=pd.read_csv(a/'train_clean.csv');y=f.Survived.values;raw=pd.read_csv(a/'titanic_student_train_polluted.csv');sk=StratifiedKFold(10,shuffle=True,random_state=42);meta=json.loads((a/'model_meta.json').read_text());W=np.load(a/'model_artifacts.npz')['w'];print('W',W.shape)
for v in ['v1','v2','v3','v4']:
 x=build_matrix(f,raw,v);print(v,x.shape,np.linalg.matrix_rank(np.c_[np.ones(len(x)),x.values]));
 for l2 in [0,.003]:
  prob=tr.oof_probabilities(x.values,y,sk,'bgd',.5,l2);print(l2,confusion_matrix(y,prob>=.5).ravel(),(y==(prob>=.5)).mean(),tr.pick_threshold(y,prob))
x=build_matrix(f,raw,'v2');z=(x.values-meta['scaler_mean'])/meta['scaler_scale'];p=tr.LogisticRegressionGD.sigmoid(np.c_[np.ones(len(x)),z]@W.T);mask=np.array([np.bincount(np.random.default_rng(1000+i).integers(0,len(y),size=len(y)),minlength=len(y))==0 for i in range(20)]).T;cnt=mask.sum(1);o=(p*mask).sum(1)/np.maximum(cnt,1);print('oob',cnt.min(),cnt.max(),cnt.mean());
for t in [.42,.44,.46,.48,.5,.52,.54,.56,.58]:print(t,confusion_matrix(y,o>=t).ravel(),(y==(o>=t)).mean())
print([(s,round(m,3),round(sd,3)) for s,m,sd in zip(x.columns,W.mean(0)[1:],W.std(0)[1:])]);print(f.groupby(['Sex','Pclass']).Survived.agg(['sum','size','mean']))
fig,ax=plt.subplots(1,2,figsize=(10,4),layout='constrained');sub=f.groupby(['Sex','Pclass']).Survived.mean().unstack().T;sub.columns=['女性','男性'];sub.plot.bar(ax=ax[0],color=['#136782','#dc8236'],rot=0);ax[0].set(xlabel='舱等',ylabel='训练集生还比例',ylim=(0,1.1));ax[0].legend(frameon=False);ax[1].plot(np.arange(42,59,2)/100,[(y==(o>=t/100)).mean() for t in range(42,59,2)],'o-',color='#136782');ax[1].set(xlabel='分类阈值',ylabel='袋外准确率');save('one')
y=pd.read_csv(b/'titanic_teacher_test_ground_truth.csv').Survived.values
for fname,key in [('knn_results','results'),('ann_results','runs')]:
 for r in json.loads((b/'outputs'/(fname+'.json')).read_text())[key]:print(fname,confusion_matrix(y,r['predictions']).ravel(),[v for v in r.values() if isinstance(v,(float,int))][:10])
sys.path.insert(0,str(c/'work'));import report2_charts as chart
y,_,C,_,A,_,B,_=chart.load();P=(C+A+B)/3
for name,q in [('C',C),('A',A),('B',B),('CA',(C+A)/2),('CB',(C+B)/2),('AB',(A+B)/2),('ABC',P)]:
 u=q.argmax(1);v=chart.hungarian_assign(chart.logn(q),chart.TRAIN_COUNTS);print(name,chart.macro_f1(y,u),chart.macro_f1(y,v),(u==y).sum(),(v==y).sum(),(u!=v).sum(),((u!=v)&(y==v)).sum(),((u!=v)&(y==u)).sum())
print(confusion_matrix(y,v));print('counts',np.bincount(u));
y=np.load(d/'学生包/train_y.npy');p=np.load(d/'boost/oof.npy');x=np.load(d/'学生包/train_x.npy');m=x[:,:,4];m=np.take_along_axis(m,np.maximum.accumulate(np.where(m!=0,np.arange(168),0),1),1);z=p-y;err=abs(z);s=err.mean(1);print('avg',s.mean(),s.std(),s.std()/len(s)**.5,np.quantile(s,[.1,.25,.5,.75,.9,.95,.99]),z.mean(),np.sqrt((z*z).mean()),np.quantile(err,[.5,.9,.95,.99]));
for sel in [m[:,72:]<0,m[:,72:]>0,m[:,72:]!=m[:,71:-1],m[:,72:]==m[:,71:-1]]:print(sel.sum(),err[sel].mean(),z[sel].mean())
ac=[np.corrcoef(z[:,:-k].ravel(),z[:,k:].ravel())[0,1] for k in range(1,25)];print('ac',ac);fig,ax=plt.subplots(1,2,figsize=(10,3.35),layout='constrained');ax[0].hist(s,bins=45,color='#186784',edgecolor='white');ax[0].set(xlabel='每条记录的 96 步 MAE',ylabel='记录数');ax[1].plot(range(1,25),ac,'o-',color='#b85622',ms=4);ax[1].set(xlabel='间隔（小时）',ylabel='同一记录内残差相关系数');save('err')
