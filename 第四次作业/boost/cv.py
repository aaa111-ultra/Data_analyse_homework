from roundmodel import *
X=data('train');Y=T.tensor(np.load(D/'train_y.npy'),device=dev);order=np.random.default_rng(42).permutation(len(Y));oof=T.zeros_like(Y)
for j,val in enumerate(np.array_split(order,5)):
 ids=T.tensor(np.setdiff1d(order,val),device=dev);net=Core().to(dev);opt=T.optim.LBFGS(net.parameters(),max_iter=95,line_search_fn='strong_wolfe',tolerance_change=1e-10)
 def closure():
  opt.zero_grad();total=0
  for i in ids.split(2500):
   r=net(X[i])-(Y[i]-37);loss=((r[:,1:]-.85*r[:,:-1]).square().mean()+.02*r.square().mean())*len(i)/len(ids);loss.backward();total+=loss.detach()
  return total
 opt.step(closure);oof[val]=forecast(net,X[val]);print(j,len(val),(oof[val]-Y[val]).abs().mean().item(),net.w.detach().cpu().numpy().round(5),flush=True)
np.save(B/'oof.npy',oof.cpu().numpy());print('OOF', (oof-Y).abs().mean().item())
