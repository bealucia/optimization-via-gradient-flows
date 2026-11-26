"""Testes dos métodos de Newton e da reprodução do exemplo de Harder.

O gráfico principal confronta somente Newton clássico e a estratégia híbrida
com primeiro passo implícito aproximado. Os testes de raiz exata são independentes.
"""
import csv
import json

import numpy as np
import pytest

from src.methods.newton import (implicit_newton, implicit_newton_step,
                                harder_fixed_point_step, harder_hybrid_scalar,
                                newton_damped)
from src.problems import trigonometric_newton as trig
from src.problems import saddle
from src.problems.coupled_nonquadratic import CoupledNonQuadratic
from src.experiments.exp4_newton_saddle import (
    experiment_implicit_harder, experiment_quadratic_local_implicit,
    experiment_newton_timing, experiment_nonquadratic_saddle)


def test_harder_first_step_and_residual():
    x=np.array([1.6])
    y, info=implicit_newton_step(trig.gradient, trig.hessian, x,
                                seed=np.array([np.pi]),jacobian=trig.implicit_jacobian)
    np.testing.assert_allclose(y,[2.703707809144613],atol=5e-12)
    assert info['success'] and info['residual']<1e-13
    np.testing.assert_allclose(trig.hessian(y) @ (y-x)+trig.gradient(x),0,atol=1e-13)
    assert info['hess_evals']>1 and info['jac_evals']>=1


def test_newton_classic_large_step_near_small_hessian():
    x=np.array([1.6]); X=newton_damped(trig.gradient,trig.hessian,x,1.,1)
    np.testing.assert_allclose(X[1,0],35.8325327355577,atol=2e-9)


@pytest.mark.parametrize('seed,expected',[
    (0.5,.47562736357891655),
    (np.pi,2.703707809144613),
    (4.3,4.3387893153629)])
def test_implicit_step_has_distinct_roots(seed,expected):
    x=np.array([1.6]); y,info=implicit_newton_step(
        trig.gradient,trig.hessian,x,seed=np.array([seed]),
        jacobian=trig.implicit_jacobian)
    assert info['success']
    np.testing.assert_allclose(y,[expected],atol=1e-10)


def test_harder_analytic_jacobian_agrees_with_finite_difference():
    x=np.array([1.6]); y=np.array([2.72]); d=1e-6
    R=lambda z:trig.hessian(z)@(z-x)+trig.gradient(x)
    fd=(R(y+np.array([d]))-R(y-np.array([d])))/(2*d)
    np.testing.assert_allclose(trig.implicit_jacobian(x,y),fd.reshape(1,1),rtol=1e-9,atol=1e-9)


def test_coupled_implicit_jacobian_agrees_with_finite_difference():
    p=CoupledNonQuadratic(2,.35)
    x=np.array([.5,-.18]); y=np.array([.2,.12]); d=1e-6
    R=lambda z:p.hessian(z)@(z-x)+p.gradient(x)
    j_fd=np.column_stack([(R(y+d*np.eye(2)[j])-R(y-d*np.eye(2)[j]))/(2*d)
                          for j in range(2)])
    np.testing.assert_allclose(p.implicit_newton_jacobian(x,y),j_fd,rtol=2e-9,atol=2e-9)


def test_quadratic_function_classic_equals_implicit():
    A=np.array([[3.,.4],[.4,2.]])
    grad=lambda x:A@x
    hess=lambda x:A.copy()
    x=np.array([.5,-.3])
    classic=newton_damped(grad,hess,x,1.,1)[-1]
    imp,info=implicit_newton_step(grad,hess,x)
    np.testing.assert_allclose(imp,classic,atol=2e-14)
    assert info['success']
    np.testing.assert_allclose(imp,np.zeros(2),atol=2e-14)


def test_saddle_quadratic_classic_equals_implicit_and_not_minimizer():
    x=np.array([.4,.8])
    classic=newton_damped(saddle.gradient,saddle.hessian,x,1.,1)[-1]
    imp,info=implicit_newton_step(saddle.gradient,saddle.hessian,x)
    np.testing.assert_allclose(imp,classic,atol=2e-14)
    assert info['success']
    assert saddle.value(np.array([0.,1.]))<saddle.value(np.zeros(2))


def test_local_quadratic_rate_both_methods():
    p=CoupledNonQuadratic(2,.35)
    direction=np.array([1.,.8]); direction/=np.linalg.norm(direction)
    radii=np.geomspace(.01,.09,10)
    errors_explicit=[];errors_implicit=[]
    for r in radii:
        x=r*direction
        xx=x+np.linalg.solve(p.hessian(x),-p.gradient(x))
        yi,inf=implicit_newton_step(p.gradient,p.hessian,x,
                                     jacobian=p.implicit_newton_jacobian)
        assert inf['success']
        errors_explicit.append(np.linalg.norm(xx))
        errors_implicit.append(np.linalg.norm(yi))
    for errors in (errors_explicit,errors_implicit):
        slope=np.polyfit(np.log(radii),np.log(errors),1)[0]
        assert 1.88<slope<2.12


def test_implicit_solver_converges_on_local_branch_without_target_oracle():
    p=CoupledNonQuadratic()
    X,info=implicit_newton(p.gradient,p.hessian,np.array([.7,.42]),8,
                           jacobian=p.implicit_newton_jacobian,grad_tol=1e-12)
    assert info['status']=='Converged'
    assert np.linalg.norm(X[-1])<1e-10
    assert info['max_implicit_residual']<1e-12
    assert info['iterations']==len(X)-1
    assert info['total_hess_evals']>=info['iterations']


def test_failed_inner_root_is_not_accepted_as_step():
    x=np.array([1.6])
    X,info=implicit_newton(trig.gradient,trig.hessian,x,2,
                           jacobian=trig.implicit_jacobian,
                           seed_function=lambda k,x:np.array([np.pi]),
                           maxfev=1)
    assert info['status']=='Root Failure'
    assert info['iterations']==0
    np.testing.assert_array_equal(X[0],x)
    assert info['inner_records'][0]['residual']>info['inner_records'][0]['tolerance']


def test_exp4_new_figures_and_tables(tmp_path):
    rows_scalar, info = experiment_implicit_harder(root=tmp_path, piloto=True)
    rows_local, rows_traj, slopes = experiment_quadratic_local_implicit(
        root=tmp_path, piloto=True)
    saddle_rows, saddle_traces = experiment_nonquadratic_saddle(root=tmp_path, piloto=True)
    timing = experiment_newton_timing(root=tmp_path, piloto=True)
    assert info['status'] == 'Converged'
    assert len(rows_scalar) >= 10 and len(rows_local) > 10
    assert 1.8 < slopes['Classico'] < 2.2
    assert 1.8 < slopes['Implicito'] < 2.2
    assert len(timing) == 4  # Dois métodos, duas funções: acoplada e sela
    assert len(saddle_rows) >= 8
    assert all(len(X)>=3 for X in saddle_traces.values())
    out = tmp_path / 'exp4_newton_saddle'
    for name in ('03_newton_implicito_harder.png',
                 '04_convergencia_quadratica_local.png',
                 '05_sela_nao_quadratica.png'):
        assert (out / 'figures' / name).is_file()
        assert (out / 'figures' / name).stat().st_size > 12000
    assert not (out / 'figures' / '03b_raizes_e_ramos_implícitos.png').exists()
    assert not (out / 'figures' / '05_custo_newton_implicito.png').exists()
    for name in ('03_harder_iteracoes.csv', '03_harder_ponto_fixo.csv',
                 '04_taxa_local_um_passo.csv',
                 '04_trajetorias_quadraticas_locais.csv',
                 '05_sela_nao_quadratica.csv',
                 '06_tempo_resumo.csv', '06_tempo_repeticoes.csv'):
        with (out / 'tables' / name).open(encoding='utf-8', newline='') as file:
            assert len(list(csv.DictReader(file))) >= 4


def test_harder_comparacao_duas_trajetorias(tmp_path):
    """Ambos partem de 1,6; o clássico chega a 10*pi e o híbrido a pi."""
    rows, info = experiment_implicit_harder(root=tmp_path, piloto=True)
    assert {r['metodo'] for r in rows} == {'Classico', 'Harder_hibrido'}
    by_method = {name:sorted((r for r in rows if r['metodo'] == name),
                              key=lambda row:row['iteracao'])
                 for name in ('Classico', 'Harder_hibrido')}
    assert all(np.isclose(r[0]['s'], 1.6) for r in by_method.values())
    classic = by_method['Classico']
    hybrid = by_method['Harder_hibrido']
    np.testing.assert_allclose(classic[1]['s'], 35.8325327355577, atol=2e-9)
    np.testing.assert_allclose(hybrid[1]['s'], 2.707395699679356, atol=2e-9)
    np.testing.assert_allclose(classic[-1]['s'], 10*np.pi, atol=1e-9)
    np.testing.assert_allclose(hybrid[-1]['s'], np.pi, atol=1e-9)
    assert hybrid[-1]['distancia_a_pi'] < 1e-10
    assert classic[-1]['distancia_a_pi'] > 20
    assert info['implicit_steps'] == 1
    assert info['explicit_steps'] >= 2



def test_harder_slides_fixed_point_ten_iterations_are_not_exact_root():
    """Slide 7: a décima aproximação é 2,7073957; não a raiz exata."""
    x0=np.array([1.6])
    y,info=harder_fixed_point_step(trig.gradient,trig.hessian,x0,iterations=10)
    assert len(info['values'])==11
    expected=[1.6,35.832532736,5.029201577,-1.608498492,28.118647739,
              2.611811082,2.758365237,2.677750747,2.717665863,
              2.696648110,2.707395700]
    np.testing.assert_allclose([row['y'] for row in info['values']],expected,
                               atol=1e-7,rtol=0)
    assert info['iterations']==10
    assert 0.004 < info['residual'] < 0.006
    assert not info['fixed_point_converged']
    exact,record=implicit_newton_step(trig.gradient,trig.hessian,x0,
             seed=np.array([2.1]),jacobian=trig.implicit_jacobian)
    assert record['success']
    assert abs(float(y[0]-exact[0]))>0.003


def test_harder_slides_hybrid_switches_after_one_approximate_step():
    X,info=harder_hybrid_scalar(trig.gradient,trig.hessian,np.array([1.6]),
                    max_steps=12,inner_iterations=10,derivative_threshold=.5)
    assert info['status']=='Converged'
    assert info['implicit_steps']==1
    assert info['explicit_steps']==3
    np.testing.assert_allclose(X[:,0],[1.6,2.707395699679356,
             3.171106262288358,3.141584081296244,3.141592653589793],atol=2e-8)
    assert info['updates'][0]['method']=='implicit_fixed_point'
    assert all(row['method']=='explicit' for row in info['updates'][1:])
    assert info['updates'][0]['implicit_residual']>1e-3
    assert np.isclose(X[-1,0],np.pi,atol=1e-12)


def test_harder_hybrid_uses_explicit_when_derivative_large():
    x0=np.array([2.7])
    X,info=harder_hybrid_scalar(trig.gradient,trig.hessian,x0,max_steps=1)
    assert info['implicit_steps']==0
    assert info['explicit_steps']==1
    expected=2.7-np.sin(2.7)/np.cos(2.7)
    np.testing.assert_allclose(X[-1,0],expected,atol=1e-13)


def test_harder_slide_export_is_simple_and_faithful(tmp_path):
    experiment_implicit_harder(root=tmp_path, piloto=True)
    out = tmp_path / 'exp4_newton_saddle'
    with (out / 'logs' / '03_harder_config.json').open(encoding='utf-8') as file:
        cfg = json.load(file)
    assert cfg['limiar_derivada'] == 0.5
    assert cfg['estrategia_hibrida']['passos_implicitos_aproximados'] == 1
    assert cfg['residuo_primeiro_passo'] > 1e-3
    assert cfg['primeiro_passo']['Harder_hibrido'] > 2.7
    assert set(cfg['primeiro_passo']) == {'Classico', 'Harder_hibrido'}
    with (out / 'tables' / '03_harder_ponto_fixo.csv').open(
        encoding='utf-8', newline='') as file:
        records = list(csv.DictReader(file))
    assert len(records) == 11
    assert np.isclose(float(records[-1]['aproximacao_y']),
                      2.707395699679356, atol=2e-9)
