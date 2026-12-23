"""运行：在第四次作业目录执行 python oil_final.py。仅依赖 NumPy。"""
import csv
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parent
DATA = ROOT / '学生包'

def predict(x):
    """从训练数据拟合后简化的热状态模型。每条记录独立初始化。"""
    x = np.atleast_3d(x) if x.ndim == 3 else x[None, :, :]
    assert x.shape[1:] == (168, 6)
    load, cool, noise, air, command, aux = x.astype(np.float64).transpose(2, 0, 1)
    mode = command[:, 0]
    assert np.all(np.abs(mode) == 1)
    slow = np.zeros(len(x))
    temp = np.full(len(x), 37.0)
    result = np.empty((len(x), 96))
    for i in range(168):
        mode = np.where(command[:, i] != 0, command[:, i], mode)
        lag4 = load[:, i-4] if i >= 4 else 0.
        lag16 = load[:, i-16] if i >= 16 else 0.
        delayed = np.where(mode < 0, lag4, lag16)
        l = load[:, i]
        slow = .988*slow + .144*np.tanh(l) + .1152*np.tanh(aux[:, i])
        target = (35 + 2*l*l + 6*np.tanh(l + .4*noise[:, i]) + 2*air[:, i]
                  + 4.5*mode + 1.2*aux[:, i] + 3*np.tanh(delayed) + slow)
        rate = .06 + .21/(1 + np.exp(-2*cool[:, i] + .5*mode))
        temp += rate*(target-temp)
        if i >= 72:
            result[:, i-72] = temp
    return result

def main():
    x = np.load(DATA/'test_x.npy'); p = predict(x)
    assert p.shape == (3389,96) and np.isfinite(p).all()
    for i in [0,1,126,1400,3388]:
        np.testing.assert_allclose(p[i],predict(x[i])[0],rtol=0,atol=1e-10)
    with (DATA/'sample_submission.csv').open(encoding='utf-8-sig') as f:
        rows = list(csv.reader(f))
    assert rows[0] == ['sample_id']+['y_step_'+str(j) for j in range(1,97)]
    assert [r[0] for r in rows[1:]] == list(map(str,range(3389)))
    path = ROOT/'submission_final.csv'
    with path.open('w',newline='',encoding='utf-8') as f:
        w = csv.writer(f); w.writerow(rows[0]);w.writerows([r[0],*map('{:.8f}'.format,y)] for r,y in zip(rows[1:],p))
    with path.open(encoding='utf-8') as f:
        a = list(csv.reader(f))
    assert a[0]==rows[0] and [r[0] for r in a]==[r[0] for r in rows]
    np.testing.assert_allclose(np.array([r[1:] for r in a[1:]],float),p,rtol=0,atol=1e-8)
    print('OK:',path,p.shape,p.size)
if __name__=='__main__':main()
