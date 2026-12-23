from train import *
def feats(x):
    l,c,d,h,m,u,*_=x.unbind(2);z=[l,c,d,h,m,u,l.square()-1,l.tanh(),u.tanh(),c.tanh(),d.tanh()]
    for i in [4,16]:
        a=nn.functional.pad(l[:,:-i],(i,0));z.extend([a.tanh(),a.tanh()*m])
    return T.stack(z,2)
class Net(nn.Module):
    def __init__(self,k):
        super().__init__();self.k=k;self.s=nn.Sequential(nn.Linear(4,12),nn.SiLU(),nn.Linear(12,3));self.rate=nn.Parameter(T.tensor([-.3,.2,-.8]));self.a=nn.Sequential(nn.Linear(5,12),nn.SiLU(),nn.Linear(12,1));self.b=nn.Sequential(nn.Linear(18,24),nn.SiLU(),nn.Linear(24,1));self.base=nn.Linear(18,1);self.time=nn.Parameter(T.arange(168).float()[:,None],requires_grad=False)
    def forward(self,x):
        f=self.s(x[:,:,[0,5,7,8]]);p=T.exp(-.015*self.rate.exp()*self.time);s=.04*p*(f/p).cumsum(1);z=T.cat([x,s],2);a=self.a(x[:,:,[1,4,9,2,10]]).squeeze(2);b=(self.base(z)+self.b(z)).squeeze(2);alpha=.02+.30*T.sigmoid(a);lp=T.log1p(-alpha).cumsum(1);out=lp.exp()*(b*alpha*(-lp).exp()).cumsum(1);return out[:,72:]
if __name__=='__main__':
    import train
    train.Thermal=Net;train.data=lambda name:feats(data(name))
    for arg in sys.argv[1:]:run(*map(int,arg.split(':')))
