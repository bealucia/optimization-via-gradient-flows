"""Exemplo escalar de Harder: f(s)=1-cos(s); grad f=sin(s)."""
import numpy as np


def _scalar(x):
    x = np.asarray(x, dtype=float)
    if x.shape != (1,) or not np.all(np.isfinite(x)):
        raise ValueError('Esperado vetor de dimensão um')
    return float(x[0])


def value(x):
    return 1.0 - float(np.cos(_scalar(x)))


def gradient(x):
    return np.array([np.sin(_scalar(x))], dtype=float)


def hessian(x):
    return np.array([[np.cos(_scalar(x))]], dtype=float)


def implicit_jacobian(x, y):
    """Derivada em y de cos(y)(y-x)+sin(x)."""
    xx, yy = _scalar(x), _scalar(y)
    return np.array([[np.cos(yy)-(yy-xx)*np.sin(yy)]], dtype=float)
