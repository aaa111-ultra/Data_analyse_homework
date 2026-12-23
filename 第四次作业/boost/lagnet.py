from train import *
def feats(x):
    l,c,d,h,m,u,*_=x.unbind(2);z=[l,c,d,h,m,u,l.square()-1,l*m,m*c,l*c,l.tanh()]
    for i in [4,16]:
        a=nn.functional.pad(l[:,:-i],(i,0));z.extend([a,a.tanh(),a*m])
    for a in [.985,.995]:
        p=a**T.arange(168,device=dev);z.extend([(f/p).cumsum(1)*p*.03 for f in [l,u]])
    return T.stack(z,2)
class Net(nn.Module):
    def __init__(self,k):
        super().__init__();self.f=nn.Sequential(nn.Linear(21,32),nn.SiLU(),nn.Linear(32,16));self.r=nn.LSTM(16,k,batch_first=True);self.head=nn.Linear(k,1)
    def forward(self,x):return self.head(self.r(self.f(x))[0][:,72:]).squeeze(-1)
if __name__=='__main__':
    import train
    train.Thermal=Net;train.data=lambda name:feats(data(name))
    for arg in sys.argv[1:]:run(*map(int,arg.split(':')))
