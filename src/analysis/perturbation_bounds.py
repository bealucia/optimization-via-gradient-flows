"""Cotas de contração e robustez dos fluxos e passos de Euler.

Hipóteses: m>0, L>=m e ||u(t)|| <= amplitude*exp(-beta*t)
(beta=0 representa forçamento uniformemente limitado). As recorrências
são válidas para passos EF/EB exatos com o forçamento amostrado nos extremos.
"""
import numpy as np


def contraction_factors(m, L, h):
    m,L,h=map(float,(m,L,h))
    if not (0<m<=L and h>0 and np.isfinite([m,L,h]).all()):
        raise ValueError('Esperado 0<m<=L e h>0, todos finitos')
    q=max(abs(1-h*m),abs(1-h*L))
    r=1/(1+h*m)
    return q,r


def discrete_forcing_bounds(norm_initial, h, m, L, values_ef, values_eb):
    """Envelopes recursivos; values_ef[k]=||u(t_k)|| e values_eb[k]=||u(t_k)||."""
    vef=np.asarray(values_ef,dtype=float)
    veb=np.asarray(values_eb,dtype=float)
    if vef.ndim!=1 or vef.shape!=veb.shape or len(vef)<2:
        raise ValueError('Forçamentos na mesma malha, ao menos dois nós')
    if np.any(vef<0) or np.any(veb<0) or not np.isfinite(vef).all() or not np.isfinite(veb).all():
        raise ValueError('Normas do forçamento devem ser não negativas e finitas')
    if not np.isfinite(norm_initial) or norm_initial<0:
        raise ValueError('Distância inicial inválida')
    q,r=contraction_factors(m,L,h)
    if q>=1: raise ValueError('Cota EF exige h<2/L')
    n=len(vef)-1
    bf=np.empty(n+1); bb=np.empty(n+1)
    bf[0]=bb[0]=float(norm_initial)
    for k in range(n):
        bf[k+1]=q*bf[k]+h*vef[k]
        bb[k+1]=r*(bb[k]+h*veb[k+1])
    return bf,bb


def continuous_exponential_bound(t, norm_initial, m, amplitude, beta=0.):
    """Convolução analítica de exp(-mt) com amplitude*exp(-beta*t)."""
    t=np.asarray(t,dtype=float)
    if np.any(t<0) or not np.isfinite(t).all() or m<=0 or amplitude<0 or beta<0:
        raise ValueError('Parâmetros não negativos e m positivo')
    if np.isclose(m,beta,rtol=1e-12,atol=1e-14):
        integral=amplitude*t*np.exp(-m*t)
    else:
        integral=amplitude*(np.exp(-beta*t)-np.exp(-m*t))/(m-beta)
    return norm_initial*np.exp(-m*t)+integral


def difference_of_functions_bound(m,L,h,n,delta,initial_error=0.):
    """Envelopes do erro para ||grad f-grad g||<=delta globalmente."""
    n=int(n)
    if n<0 or delta<0 or initial_error<0: raise ValueError('Parâmetros inválidos')
    norm=np.full(n+1,float(delta))
    if n==0:
        return np.array([float(initial_error)]),np.array([float(initial_error)])
    return discrete_forcing_bounds(initial_error,h,m,L,norm,norm)
