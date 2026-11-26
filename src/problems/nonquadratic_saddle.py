"""Sela não quadrática com Hessiana globalmente invertível.

f_k,eps(x, y) = (x² - k*y²)/2 + eps[sin(x+y) - (x+y)].
H(x,y) = diag(1,-k) - eps sin(x+y) * 11^T;
det H = -k + (k-1)*eps*sin(x+y) < 0 (k>=1, 0<eps<1/2).
A escolha k=2 evita uma degenerescência algébrica do caso k=1,
no qual ambas as variantes de Newton alcançam a origem em dois passos.
A origem é um ponto crítico não degenerado de sela, não um minimizador.
"""
from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class NonquadraticSaddle:
    kappa: float = 2.0
    epsilon: float = 0.30

    def __post_init__(self):
        if not np.isfinite(self.kappa) or not self.kappa >= 1:
            raise ValueError('kappa deve ser >= 1')
        if not np.isfinite(self.epsilon) or not 0 < self.epsilon < 0.5:
            raise ValueError('Exigir 0 < epsilon < 1/2')

    @staticmethod
    def _state(x):
        x = np.asarray(x, dtype=float)
        if x.shape != (2,) or not np.isfinite(x).all():
            raise ValueError('Estado deve pertencer a R^2 e ser finito')
        return x

    def value(self, x):
        x = self._state(x)
        s = x.sum()
        return float(0.5*(x[0]**2 - self.kappa*x[1]**2) + self.epsilon*(np.sin(s)-s))

    def gradient(self, x):
        x = self._state(x)
        a = self.epsilon*(np.cos(x.sum())-1.)
        return np.array([x[0]+a, -self.kappa*x[1]+a], dtype=float)

    def hessian(self, x):
        x = self._state(x)
        a = -self.epsilon*np.sin(x.sum())
        return np.array([[1+a, a], [a, -self.kappa+a]], dtype=float)

    def implicit_newton_jacobian(self, x, y):
        """D_y[H(y)(y-x) + grad f(x)], com terceira derivada analítica."""
        x, y = self._state(x), self._state(y)
        return self.hessian(y) - (
            self.epsilon*np.cos(y.sum())*(y-x).sum()*np.ones((2, 2))
        )
