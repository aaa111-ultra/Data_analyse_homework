from pathlib import Path
import numpy as np, matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
plt.rcParams['font.sans-serif']=['Microsoft YaHei'];plt.rcParams['axes.unicode_minus']=False
w=Path(__file__).parent;r=Path('第四次作业'); y=np.load(r/'学生包/train_y.npy');p=np.load(r/'boost/oof.npy');e=np.abs(y-p);print(e.shape,e.mean(),e.reshape(-1,4,24).mean((0,2)))
f,ax=plt.subplots(1,2,figsize=(10,3.2),layout='constrained');x=np.arange(1,97);i=np.argsort(e.mean(1))[len(e)//2];print(i,e[i].mean());a,b=ax;a.plot(x,y[i],color='#155380',label='实际油温');a.plot(x,p[i],color='#c55822',ls='--',label='折外预测');a.legend(ncol=2,frameon=False);a.set_title('样本 '+str(i)+'：误差处于中位数的记录');b.plot(x,e.mean(0),color='#06766f');b.axhline(e.mean(),ls='--',color='#c55822',label='整体 MAE %.5f'%e.mean());b.legend(frameon=False);b.set_title('全部训练样本的逐小时折外 MAE');
for a in ax:a.set_xticks([1,24,48,72,96]);a.set_xlabel('预测步长（小时）');a.grid(axis='y',alpha=.22);a.spines[['top','right']].set_visible(False)
f.savefig(w/'oil.png',dpi=200)
