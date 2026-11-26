"""Testes teóricos independentes para experimentos de robustez e sensibilidade."""
import csv
import json
import numpy as np
from scipy.integrate import solve_ivp

from src.analysis.perturbation_bounds import (
    contraction_factors, continuous_exponential_bound,
    discrete_forcing_bounds, difference_of_functions_bound,
)
from src.analysis.sensitivity import discrete_sensitivity
from src.methods.euler import forward_euler, backward_euler
from src.problems.coupled_nonquadratic import CoupledNonQuadratic
from src.problems.strongly_convex import StronglyConvex
from src.problems.linear_perturbation import LinearTilt
from src.experiments.exp2_robustness_sensitivity import (
    experiment_coupled_forcing, experiment_coupled_function_change,
    experiment_coupled_discrete_sensitivity,
)


def test_bound_continuous_forcamento_constante_e_exponencial():
    t=np.linspace(0,6,13)
    m=1.4;delta=.27;E0=.14
    observed=continuous_exponential_bound(t,E0,m,delta,0)
    expected=E0*np.exp(-m*t)+delta/m*(1-np.exp(-m*t))
    np.testing.assert_allclose(observed,expected,rtol=1e-12)
    # Resonância beta=m, limite da integral correto (sem 0/0).
    np.testing.assert_allclose(continuous_exponential_bound(t,0,m,delta,beta=m),
                               delta*t*np.exp(-m*t))
    beta=.65
    expected=E0*np.exp(-m*t)+delta*(np.exp(-beta*t)-np.exp(-m*t))/(m-beta)
    np.testing.assert_allclose(continuous_exponential_bound(t,E0,m,delta,beta),expected)


def test_amostragem_forcamento_nos_extremos_do_intervalo():
    p=StronglyConvex(2.,0.)
    u=lambda t:np.array([t,0.])
    h=.2;x0=np.zeros(2)
    ef,ei=forward_euler(p.gradient,x0,h,1,forcing=u)
    eb,bi=backward_euler(p.gradient,p.hessian,x0,h,1,forcing=u)
    np.testing.assert_allclose(ef[-1],[0,0],atol=1e-14)
    np.testing.assert_allclose(eb[-1],[h*h/(1+h),0],atol=1e-13)
    assert ei['forcing_evals']==1 and bi['forcing_evals']==1
    assert bi['max_implicit_residual']<1e-12


def test_quadratica_constante_atinge_as_cotas_de_robustez():
    p=StronglyConvex(2.,0.);m,L=p.m,p.L
    h=.3;n=25;delta=.14
    u=lambda _: np.array([delta,0.])
    ini=np.zeros(2)
    t=h*np.arange(n+1)
    upper=continuous_exponential_bound(t,0,m,delta)
    exact=(delta/m)*(1-np.exp(-m*t))
    np.testing.assert_allclose(exact,upper)
    ef,_=forward_euler(p.gradient,ini,h,n,forcing=u)
    eb,_=backward_euler(p.gradient,p.hessian,ini,h,n,forcing=u)
    assert contraction_factors(m,L,h)[0]==1-h*m
    norm_forcing=np.full(n+1,delta)
    boundEF,boundEB=discrete_forcing_bounds(0.,h,m,L,norm_forcing,norm_forcing)
    np.testing.assert_allclose(ef[:,0],boundEF,rtol=1e-12,atol=1e-12)
    np.testing.assert_allclose(eb[:,0],boundEB,rtol=1e-12,atol=1e-12)
    assert ef[-1,0]<delta/m and eb[-1,0]<delta/m


def test_perturbacao_linear_equivalente_ao_forcamento_constante():
    p=StronglyConvex(2.,0.)
    v=np.array([.14,0.])
    q=LinearTilt(p,v)
    np.testing.assert_allclose(q.gradient([1,2]),p.gradient([1,2])-v)
    np.testing.assert_allclose(q.hessian([1,2]),p.hessian([1,2]))
    a=np.array([1.2,.8]);h=.3;n=15
    for m in ('EF','EB'):
        if m=='EF':
            via_func,_=forward_euler(q.gradient,a,h,n)
            via_force,_=forward_euler(p.gradient,a,h,n,forcing=lambda _:v)
        else:
            via_func,_=backward_euler(q.gradient,q.hessian,a,h,n)
            via_force,_=backward_euler(p.gradient,p.hessian,a,h,n,forcing=lambda _:v)
        np.testing.assert_allclose(via_func,via_force,rtol=1e-13,atol=1e-13)


def test_familia_epsilon_e_limites_globais():
    p=CoupledNonQuadratic(2.,.35)
    q=CoupledNonQuadratic(2.,.20)
    m,L=p.sharp_bounds()
    assert 0<p.m<=m and L<=p.L
    delta=p.gradient_gap_bound(q)
    assert np.isclose(delta,2*np.sqrt(2)*.15)
    for x in ([1.2,.8],[0.,0.],[-3,7],[np.pi/4,np.pi/4]):
        assert np.linalg.norm(p.gradient(x)-q.gradient(x)) <= delta+1e-13
        e=np.linalg.eigvalsh(p.hessian(x))
        assert e[0]>=m-1e-12 and e[-1]<=L+1e-12


def test_sensibilidade_discreta_quadratica_matrizes_exatas():
    p=StronglyConvex(2.,0.);a=np.array([1.2,.8]);h=.2;n=12
    for m in ('EF','EB'):
        if m=='EF':
            X,_=forward_euler(p.gradient,a,h,n)
            factors=np.array([1-h,1-2*h])
        else:
            X,_=backward_euler(p.gradient,p.hessian,a,h,n)
            factors=np.array([1/(1+h),1/(1+2*h)])
        S=discrete_sensitivity(p.hessian,X,h,m)
        expected=np.asarray([np.diag(factors**k) for k in range(n+1)])
        np.testing.assert_allclose(S,expected,rtol=1e-12,atol=1e-12)
        q,r=contraction_factors(p.m,p.L,h)
        rates=q if m=='EF' else r
        assert all(np.linalg.norm(s,2) <= rates**k+1e-12 for k,s in enumerate(S))


def test_saidas_novas_com_residuos_e_dados_reproduziveis(tmp_path):
    forcing=experiment_coupled_forcing(piloto=True,root=tmp_path)
    changing=experiment_coupled_function_change(piloto=True,root=tmp_path)
    sensitivity=experiment_coupled_discrete_sensitivity(piloto=True,root=tmp_path)
    assert len(forcing)==126 and len(changing)==126 and len(sensitivity)==6
    base=tmp_path/'exp2_robustness_sensitivity'
    for file in (
        'figures/04_acoplada_forcamento.png',
        'figures/05_variacao_funcao.png',
        'figures/06_sensibilidade_discreta.png',
        'tables/04_forcamento_distancias.csv',
        'tables/05_variacao_funcao.csv',
        'tables/06_sensibilidade_discreta.csv',
        'tables/06_ordem_sensibilidade.csv',
        'logs/04_forcamento_config.json',
        'logs/05_variacao_funcao_config.json',
        'logs/06_sensibilidade_discreta_config.json',
    ):
        assert (base/file).is_file() and (base/file).stat().st_size>100
    for file in ('04_forcamento_distancias.csv','05_variacao_funcao.csv'):
        with (base/'tables'/file).open(newline='',encoding='utf-8') as f:
            rows=list(csv.DictReader(f))
        assert all(float(x['distancia'])<=float(x['cota'])+2e-8 for x in rows)
    with (base/'tables/06_ordem_sensibilidade.csv').open(newline='',encoding='utf-8') as f:
        slopes=list(csv.DictReader(f))
    assert max(float(x['max_erro_diferenca_finita']) for x in slopes)<2e-4
    for method in ('EF','EB'):
        vals=sorted((float(r['h']),float(r['erro_final'])) for r in slopes if r['metodo']==method)
        assert vals[0][1]<vals[-1][1]
    with (base/'logs/04_forcamento_config.json').open(encoding='utf-8') as f:
        cfg=json.load(f)
    assert max(s['discrepancia_referencia_forcada'] for s in cfg['cenarios'])<1e-8


def test_forcamento_temporal_nao_usa_parada_de_otimizacao():
    import pytest
    p=StronglyConvex(2.,0.)
    a=np.array([1.0,1.0]);u=lambda _:np.array([.1,0.])
    with pytest.raises(ValueError,match='n_steps fixos'):
        forward_euler(p.gradient,a,.2,10,tol_grad=1e-6,forcing=u)
    with pytest.raises(ValueError,match='n_steps fixos'):
        backward_euler(p.gradient,p.hessian,a,.2,10,tol_grad=1e-6,forcing=u)
