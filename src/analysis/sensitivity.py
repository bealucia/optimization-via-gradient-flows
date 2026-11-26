"""Equação variacional de EF e EB (derivadas dos mapas discretos)."""
import numpy as np


def discrete_sensitivity(hessian, trajectory, h, method, S0=None):
    trajectory=np.asarray(trajectory,dtype=float)
    if trajectory.ndim!=2 or len(trajectory)<1 or h<=0 or not np.isfinite(trajectory).all():
        raise ValueError('Trajetória ou passo inválido')
    d=trajectory.shape[1]
    S=np.eye(d) if S0 is None else np.asarray(S0,dtype=float).copy()
    if S.shape!=(d,d): raise ValueError('S0 deve ser matriz dxd')
    result=[S.copy()]
    for k in range(len(trajectory)-1):
        if method=='EF':
            H=np.asarray(hessian(trajectory[k]),dtype=float)
            S=(np.eye(d)-h*H)@S
        elif method=='EB':
            H=np.asarray(hessian(trajectory[k+1]),dtype=float)
            S=np.linalg.solve(np.eye(d)+h*H,S)
        else:
            raise ValueError('method deve ser EF ou EB')
        result.append(S.copy())
    return np.asarray(result)
