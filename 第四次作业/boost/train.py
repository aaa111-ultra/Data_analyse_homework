import torch as T, numpy as np,time,sys,csv
from torch import nn
from pathlib import Path
D=Path('学生包');B=Path('boost');T.set_num_threads(2);T.backends.cuda.matmul.allow_tf32=True
v,t=np.split(np.random.default_rng(42).permutation(13673),[1367]);dev='cuda'
def data(name):
    a=np.load(D/(name+'_x.npy'));m=a[:,:,4];s=np.take_along_axis(m,np.maximum.accumulate(np.where(m!=0,np.arange(168),0),1),1)
    l,c,d,h,_,u=a.transpose(2,0,1);z=np.dstack([l,c,d,h,s,u,l*l-1,l*s]);return T.tensor(z,device=dev)
class Thermal(nn.Module):
    def __init__(self,k):
        super().__init__();self.k=k
        if k<=3:self.body=nn.Sequential(nn.Linear(8,32),nn.SiLU(),nn.Linear(32,32),nn.SiLU(),nn.Linear(32,2*k))
        else:self.body=nn.LSTM(8,k,batch_first=True);self.head=nn.Linear(k,1)
    def forward(self,x):
        if self.k>3:return self.head(self.body(x)[0][:,72:]).squeeze(-1)
        a,b=self.body(x).chunk(2,2);logp=-.07*T.nn.functional.softplus(a+.5).cumsum(1);h=logp.exp()*(b*(-logp).exp()).cumsum(1);return .1*h[:,72:].sum(2)
@T.no_grad()
def pred(net,x):return T.cat([net(z) for z in x.split(384)])*8+37
def run(k,seed,ep,full=False):
    T.manual_seed(seed);net=Thermal(k).to(dev); name=f'm{k}_{seed}'+('_all' if full else '');X=data('train');Y=T.tensor(np.load(D/'train_y.npy'),device=dev);ids=T.tensor(np.arange(len(X)) if full else t,device=dev);opt=T.optim.AdamW(net.parameters(),lr=.007,fused=True,weight_decay=.0002);start=time.time();best=100
    for i in range(ep):
        opt.param_groups[0]['lr']=(.008 if k<4 else .005)*(.01+.99*np.cos(i/ep*1.5708)**2)
        for j in ids[T.randperm(len(ids),device=dev)].split(256):
            opt.zero_grad();r=net(X[j])-(Y[j]-37)/8; loss=(r.square()+.0009).sqrt().mean();loss.backward();opt.step()
        if i%3==0 or i>=ep-6:
            p=pred(net,X[v]);e=(p-Y[v]).abs();mae=e.mean().item();print(name,i+1,round(mae,6),e.reshape(-1,4,24).mean((0,2)).cpu().numpy(),int(time.time()-start),flush=True)
            if (not full and mae<best) or i==ep-1 and full:
                best=mae;T.save(net.state_dict(),B/(name+'.pt'));np.save(B/(name+'.npy'),p.cpu().numpy())
    net.load_state_dict(T.load(B/(name+'.pt'),weights_only=True));np.save(B/(name+'_test.npy'),pred(net,data('test')).cpu().numpy())
if __name__=='__main__':
    for arg in sys.argv[1:]:run(*map(int,arg.split(':')))
