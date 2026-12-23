from train import *
T.backends.cuda.matmul.allow_tf32=False
class Physics(nn.Module):
 def __init__(self):
  super().__init__();self.w=nn.Parameter(T.tensor([-2.,2.,6.,.85,2.,4.5,1.2,3.,1.,1.5,1.5,1.,.055,.22,2.,-.5,1.,.55,.45,1.,1.,1.,.0,.0,.0,.0,.0,.0,.0,.0,.0]))
 def forward(self,x):
  l,c,d,h,m,u=x[:,:,:6].unbind(2);w=self.w
  lag=T.where(m<0,nn.functional.pad(l[:,:-4],(4,0)),nn.functional.pad(l[:,:-16],(16,0)))
  p=T.exp(-.012*w[16]*T.arange(168,device=x.device));s=p*((w[17]*(w[19]*l).tanh()+w[18]*(w[20]*u).tanh()+w[22])/p).cumsum(1)*.2
  a=w[12]+w[13]*T.sigmoid(w[14]*c+w[15]*m+w[23]+w[24]*d)
  eq=w[0]+w[1]*l*l+w[2]*(w[3]*l).tanh()+w[4]*h+w[5]*m+w[6]*u+w[7]*(w[8]*lag).tanh()+w[9]*d+w[10]*m*(w[11]*d).tanh()+w[21]*s+w[25]*l+w[26]*d.tanh()+w[27]*s**3+w[28]*s*m+w[29]*c+w[30]*d*m
  lp=T.log1p(-a).cumsum(1);return (lp.exp()*(a*eq*(-lp).exp()).cumsum(1))[:,72:]
@T.no_grad()
def forecast(model,x):return T.cat([model(z) for z in x.split(512)])+37

def fit(net,X,Y,ids,tag,n=100,rho=.85):
 opt=T.optim.LBFGS(net.parameters(),max_iter=10,history_size=50,line_search_fn='strong_wolfe',tolerance_change=1e-10)
 def closure():
  opt.zero_grad();total=0
  for i in ids.split(2400):
   r=net(X[i])-(Y[i]-37);loss=((r[:,1:]-rho*r[:,:-1]).square().mean()+.02*r.square().mean())*len(i)/len(ids);loss.backward();total+=loss.detach()
  return total
 for j in range(n//10):
  loss=opt.step(closure);p=forecast(net,X[v]);print(tag,j,loss.item(),(p-Y[v]).abs().mean().item(),net.w.detach().cpu().numpy().round(5),flush=True)
 T.save(net.state_dict(),B/(tag+'.pt'));np.save(B/(tag+'.npy'),p.cpu().numpy());np.save(B/(tag+'_test.npy'),forecast(net,data('test')).cpu().numpy())
if __name__=='__main__':
 X=data('train');Y=T.tensor(np.load(D/'train_y.npy'),device=dev);net=Physics().to(dev);fit(net,X,Y,T.tensor(t,device=dev),'phys',130)
