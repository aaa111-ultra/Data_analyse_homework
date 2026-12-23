# 对现有固定系数模型作单因素敏感性分析，不重新训练，不读取测试集。
from pathlib import Path
import numpy as np
import sys
root=Path(__file__).resolve().parent
if not (root/'第四次作业').exists():root=root.parents[2]
sys.path.insert(0,str(root/'第四次作业'))
from oil_final import predict
base=root/'第四次作业'/'学生包';v=np.random.default_rng(42).permutation(13673)[:1367];x=np.load(base/'train_x.npy')[v];y=np.load(base/'train_y.npy')[v]
def variant(change):
 l,c,d,a,m,u=x.astype(float).transpose(2,0,1);s=0;t=37;mode=m[:,0];pred=[]
 for j in range(168):
  mode=np.where(m[:,j]!=0,m[:,j],mode);lag4=l[:,j-4] if j>=4 else 0;lag16=l[:,j-16] if j>=16 else 0
  h={'four':lag4,'long':lag16,'now':l[:,j]}.get(change,np.where(mode<0,lag4,lag16))
  s=.988*s+.144*np.tanh(l[:,j])+.1152*np.tanh(u[:,j]);e=35+2*l[:,j]**2+6*np.tanh(l[:,j]+.4*d[:,j])+2*a[:,j]+4.5*mode+1.2*u[:,j]+3*np.tanh(h)+(0 if change=='slow' else s)
  r=.165 if change=='rate' else .06+.21/(1+np.exp(-2*c[:,j]+.5*mode));t=t+r*(e-t)
  if j==71 and change=='cold':t=37;s=0
  if j>=72:pred.append(t)
 return np.stack(pred,1)
ref=predict(x);np.testing.assert_allclose(ref,variant('base'),atol=1e-10,rtol=0)
for key in ['base','four','long','now','slow','rate','cold']:
 e=abs(y-variant(key));print(key,e.mean(),e.reshape(-1,4,24).mean((0,2)),(e.mean(1)>abs(y-ref).mean(1)).mean())
