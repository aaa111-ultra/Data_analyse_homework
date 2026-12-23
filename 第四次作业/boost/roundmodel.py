from core import *
def rounded():
 net=Core().to(dev);net.w.data[:]=T.tensor([-2.,2.,6.,1.,.4,2.,4.5,1.2,3.,1.,.06,.21,2.,-.5,-np.log(.988)/.012,.72,.576,1.,1.,0.,0.,0.,0.,0.],device=dev);return net
if __name__=='__main__':
 X=data('train');Y=T.tensor(np.load(D/'train_y.npy'),device=dev);net=rounded();p=forecast(net,X);np.save(B/'round.npy',p[v].cpu().numpy());np.save(B/'round_test.npy',forecast(net,data('test')).cpu().numpy());r=Y-p;l,c,d,h,m,u=X[:,:,:6].unbind(2);a=.06+.21*T.sigmoid(2*c-.5*m);e=r[:,1:]-(1-a[:,73:])*r[:,:-1];print('errors',r.std(),e.std(),e.mean(),r.abs().mean(),r[v].abs().mean(),r[t].abs().mean());print('ac',[(e[:,k:]*e[:,:-k]).mean().item() for k in [1,2,3,4,5,6,8,10,16,24,36,48,60,72,84]]);print('mae',r.abs().mean(0)[::4]);print('by a')
 for i in np.arange(.06,.27,.02):
  z=e[(a[:,73:]>i)&(a[:,73:]<=i+.02)];print(round(i,2),z.mean().item(),z.std().item(),(z**4).mean().item()/z.var().item()**2)
 print('residual quantiles',T.quantile(e,T.tensor([.00001,.001,.01,.1,.5,.9,.99,.999,.99999],device=dev)))
 print('score SE',r.abs().mean(1).std().item()/len(X)**.5)
