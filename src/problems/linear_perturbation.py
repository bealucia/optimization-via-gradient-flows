"""Perturbação -b^T x da função objetivo, equivalente a forçamento u=b."""
from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class LinearTilt:
    base: object
    b: object

    def __post_init__(self):
        b=np.asarray(self.b,dtype=float).copy()
        if b.ndim!=1 or b.size==0 or not np.isfinite(b).all():
            raise ValueError('b deve ser vetor finito')
        object.__setattr__(self,'b',b)

    @property
    def m(self): return self.base.m

    @property
    def L(self): return self.base.L

    def value(self,x):
        x=np.asarray(x,dtype=float)
        return self.base.value(x)-float(self.b@x)

    def gradient(self,x):
        return self.base.gradient(x)-self.b

    def hessian(self,x):
        return self.base.hessian(x)
