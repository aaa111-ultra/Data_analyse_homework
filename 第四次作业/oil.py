"""Run from the experiment directory; only student package files required."""
from pathlib import Path
import csv, time, numpy as np, torch
from torch import nn
from scipy.signal import lfilter
D=Path('学生包'); torch.set_num_threads(5); torch.manual_seed(42)
print(torch.__version__,np.__version__,time.ctime())
x=np.load(D/'train_x.npy'); y=np.load(D/'train_y.npy')
v,t=np.split(np.random.default_rng(42).permutation(len(x)),[1367])
def features(x):
    # No cross-sample state: a zero instruction preserves the previous mode.
    m=x[:,:,4]; idx=np.maximum.accumulate(np.where(m!=0,np.arange(168),0),axis=1)
    mode=np.take_along_axis(m,idx,axis=1)
    z=np.dstack([x,mode,x[:,:,0]**2-1,x[:,:,0]*mode])
    parts=[z]
    for a in (.8,.95,.985):
        parts.append(lfilter([1-a],[1,-a],z,axis=1).astype('f'))
    return torch.from_numpy(np.concatenate(parts,axis=2))
X=features(x);Y=torch.from_numpy((y-37)/8)
def score(pred):
    err=np.abs(y[v]-pred); print(round(err.mean(),6),err.reshape(-1,4,24).mean((0,2)),flush=True)
score(np.median(y[t],0))
for k in [6,7,36]:
    def mat(i):
        z=X[i,72:,:k].numpy().reshape(-1,k).astype(float);return np.column_stack([z,np.ones(len(z))])
    A=mat(t);w=np.linalg.solve(A.T@A+np.eye(k+1)*.001,A.T@y[t].ravel());del A
    score((mat(v)@w).reshape(-1,96))
class Model(nn.Module):
    def __init__(self):
        super().__init__(); self.rnn=nn.LSTM(36,40,batch_first=True);self.head=nn.Sequential(nn.Linear(76,32),nn.SiLU(),nn.Linear(32,1))
    def forward(self,z):
        h,_=self.rnn(z);return self.head(torch.cat([h[:,72:],z[:,72:]],2)).squeeze(-1)
net=Model();opt=torch.optim.AdamW(net.parameters(),lr=.005,weight_decay=.0001)
@torch.no_grad()
def predict(z):return torch.cat([net(a) for a in z.split(128)]).numpy()*8+37
best=100
for epoch in range(30):
    for g in opt.param_groups:g['lr']=.005*(.5**(epoch//6))
    for ids in torch.tensor(t)[torch.randperm(len(t))].split(192):
        opt.zero_grad(); r=net(X[ids])-Y[ids];loss=(r.square()+.0004).sqrt().mean();loss.backward();opt.step()
    pred=predict(X[v]); print(time.ctime(),epoch+1,end=' ');score(pred)
    mae=np.abs(pred-y[v]).mean()
    if mae<best:
        best=mae;torch.save(net.state_dict(),'best.pt');np.savez('validation.npz',actual=y[v],pred=pred,ids=v)
net.load_state_dict(torch.load('best.pt',weights_only=True));test=features(np.load(D/'test_x.npy'));out=predict(test)
assert out.shape==(3389,96) and np.isfinite(out).all()
assert np.allclose(out[0],predict(test[:1])[0],atol=1e-4)
with open(D/'sample_submission.csv',encoding='utf-8-sig') as f: rows=list(csv.reader(f))
assert [int(r[0]) for r in rows[1:]]==list(range(3389))
with open('submission.csv','w',encoding='utf-8',newline='') as f:
    writer=csv.writer(f);writer.writerow(rows[0]);writer.writerows([r[0],*map('{:.6f}'.format,p)] for r,p in zip(rows[1:],out))
