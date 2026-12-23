from train import *
def feats(x):
    l,c,d,h,m,u,*_=x.unbind(2);z=[l,c,d,h,m,u,l.square()-1,l.tanh(),u.tanh(),c.tanh()]
    for i in [4,16]:
        a=nn.functional.pad(l[:,:-i],(i,0));z.extend([a.tanh(),a.tanh()*m])
    for a in [.985,.99]:
        p=a**T.arange(168,device=dev);z.extend([(f/p).cumsum(1)*p*.06 for f in [l.tanh(),u.tanh()]])
    return T.stack(z,2)
class Net(nn.Module):
    def __init__(self,k):
        super().__init__();self.f=nn.Sequential(nn.Linear(18,k),nn.SiLU(),nn.Linear(k,2));self.lin=nn.Linear(18,2);self.r=nn.LSTM(18,16,batch_first=True);self.head=nn.Linear(16,1);self.k=k
    def forward(self,x):
        a,b=(self.f(x)+self.lin(x)).unbind(2);alpha=.04+.3*T.sigmoid(a);lp=T.log1p(-alpha).cumsum(1);p=lp.exp()*(b*alpha*(-lp).exp()).cumsum(1)
        if self.k!=24:p=p+.2*self.head(self.r(x)[0]).squeeze(-1)
        return p[:,72:]
if __name__=='__main__':
    import train
    train.Thermal=Net;train.data=lambda name:feats(data(name))
    for arg in sys.argv[1:]:run(*map(int,arg.split(':')))
