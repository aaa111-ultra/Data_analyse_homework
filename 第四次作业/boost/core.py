from physics import *
class Core(nn.Module):
 def __init__(self):
  super().__init__();self.w=nn.Parameter(T.tensor([-2.,2.,6.,1.,.4,2.,4.5,1.2,3.,1.,.05,.23,1.7,-.45,1.,.72,.58,1.,1.,0.,0.,0.,0.,0.]))
 def forward(self,x):
  l,c,d,h,m,u=x[:,:,:6].unbind(2);w=self.w
  lag=T.where(m<0,nn.functional.pad(l[:,:-4],(4,0)),nn.functional.pad(l[:,:-16],(16,0)))
  p=T.exp(-.012*w[14]*T.arange(168,device=x.device));s=p*((w[15]*(w[17]*l).tanh()+w[16]*(w[18]*u).tanh()+w[19])/p).cumsum(1)*.2
  a=w[10]+w[11]*T.sigmoid(w[12]*c+w[13]*m+w[20]+w[21]*d)
  eq=w[0]+w[1]*l*l+w[2]*(w[3]*l+w[4]*d).tanh()+w[5]*h+w[6]*m+w[7]*u+w[8]*(w[9]*lag).tanh()+s+w[22]*l+w[23]*d
  lp=T.log1p(-a).cumsum(1);return (lp.exp()*(a*eq*(-lp).exp()).cumsum(1))[:,72:]
if __name__=='__main__':
 X=data('train');Y=T.tensor(np.load(D/'train_y.npy'),device=dev);net=Core().to(dev);fit(net,X,Y,T.tensor(t,device=dev),'core',100)
