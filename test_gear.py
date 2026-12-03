import numpy as np
from gear_reference import calibrate, predict, residual

def test_exact_proxy():
    x=np.zeros((20,2,2)); x[:,1,:]=[1,2]; x[:,0,:]=[2,4]
    selected=np.ones((20,2),bool); weights=np.tile([0.3,0.7],(20,1))
    s=calibrate(x,selected,np.array([False,True]),min_pairs=1)
    pred,mass=predict(x,selected,weights,s,0.5)
    assert np.allclose(pred, 0.3*x[:,0]+0.7*x[:,1],atol=1e-4)
    assert np.allclose(mass,0.3)

def test_missing_fallback():
    x=np.array([[[2.,4.],[1.,2.]],[[5.,7.],[6.,8.]]]); sel=np.array([[True,False],[False,True]])
    s=calibrate(x,sel,np.array([False,True]),min_pairs=1)
    out,mass=predict(x,sel,np.array([[1.,0.],[0.,1.]]),s,0.9)
    assert np.allclose(out[0],[2.,4.]) and np.allclose(out[1],[6.,8.])
    assert np.array_equal(mass,[1.,0.])
    assert np.array_equal(residual(np.ones((2,2)),mass,np.ones((1,2)),np.ones((2,1)))[1],[0.,0.])

if __name__ == '__main__':
    test_exact_proxy(); test_missing_fallback(); print('2 tests passed')
