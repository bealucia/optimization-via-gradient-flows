"""Validações independentes da sela não quadrática e do benchmark de Newton."""
import csv
import json
import numpy as np

from src.problems.nonquadratic_saddle import NonquadraticSaddle
from src.methods.newton import implicit_newton_step
from src.experiments.exp4_newton_saddle import (
    _case_trajectory, experiment_nonquadratic_saddle, experiment_newton_timing,
)


def test_nonquadratic_saddle_origin_and_hessian_indefinite():
    problem = NonquadraticSaddle(kappa=2., epsilon=.30)
    np.testing.assert_allclose(problem.gradient(np.zeros(2)), 0., atol=0)
    for x in (np.array([0.,0.]), np.array([.7,-.5]), np.array([3.,-4.])):
        h = problem.hessian(x)
        expected_det = -problem.kappa + (problem.kappa-1)*problem.epsilon*np.sin(x.sum())
        np.testing.assert_allclose(np.linalg.det(h), expected_det, atol=1e-13)
        assert np.linalg.det(h) < -1.6
        assert np.linalg.eigvalsh(h)[0] < 0 < np.linalg.eigvalsh(h)[1]
    assert problem.value([0., .2]) < problem.value([0., 0.])
    assert problem.value([.2, 0.]) > problem.value([0., 0.])


def test_nonquadratic_saddle_gradient_hessian_and_jacobian_finite_difference():
    p = NonquadraticSaddle(kappa=2., epsilon=.30)
    x = np.array([.4, .3]); y = np.array([.2, -.15]); h = 1e-6
    E = np.eye(2)
    grad_fd = np.array([(p.value(x+h*e)-p.value(x-h*e))/(2*h) for e in E])
    hess_fd = np.column_stack([(p.gradient(x+h*e)-p.gradient(x-h*e))/(2*h)
                               for e in E])
    residual = lambda z: p.hessian(z)@(z-x)+p.gradient(x)
    jac_fd = np.column_stack([(residual(y+h*e)-residual(y-h*e))/(2*h)
                              for e in E])
    np.testing.assert_allclose(p.gradient(x), grad_fd, rtol=1e-8, atol=1e-9)
    np.testing.assert_allclose(p.hessian(x), hess_fd, rtol=1e-8, atol=1e-9)
    np.testing.assert_allclose(p.implicit_newton_jacobian(x,y), jac_fd,
                               rtol=1e-8, atol=1e-9)


def test_nonquadratic_saddle_both_newton_converge_locally():
    p = NonquadraticSaddle(kappa=2., epsilon=.3)
    x0 = np.array([.6, .45])
    for method in ('Classico', 'Implicito'):
        X, info = _case_trajectory(p, x0, method, tolerance=1e-12, max_steps=12)
        assert info['estado'] == 'Converged'
        assert 2 < len(X)-1 <= 6  # evita o caso algébrico trivial de dois passos
        assert np.linalg.norm(p.gradient(X[-1])) <= 1e-12
        np.testing.assert_allclose(X[-1], np.zeros(2), atol=1e-10)
    y, step_info = implicit_newton_step(
        p.gradient, p.hessian, x0, jacobian=p.implicit_newton_jacobian)
    assert step_info['success']
    assert step_info['residual'] < 1e-11
    assert np.linalg.norm(y) > 1e-3


def test_nonquadratic_saddle_figure_and_timing_table(tmp_path):
    rows, traces = experiment_nonquadratic_saddle(root=tmp_path, piloto=True)
    benchmark = experiment_newton_timing(root=tmp_path, piloto=True)
    assert {r['metodo'] for r in rows} == {'Classico', 'Implicito'}
    assert set(traces) == {'Classico', 'Implicito'}
    assert len(benchmark) == 4
    out = tmp_path/'exp4_newton_saddle'
    assert (out/'figures'/'05_sela_nao_quadratica.png').stat().st_size > 15000
    assert not (out/'figures'/'05_custo_newton_implicito.png').exists()
    assert set(r['caso'] for r in benchmark) == {'Acoplada convexa', 'Sela não quadrática'}
    for record in benchmark:
        assert record['status'] == 'Converged'
        assert record['tempo_mediano_ms'] > 0
        assert record['tempo_q1_ms'] <= record['tempo_mediano_ms'] <= record['tempo_q3_ms']
        assert record['norma_gradiente_final'] <= record['tolerancia_gradiente']
        assert record['iteracoes_externas'] > 0
    for filename in ('05_sela_nao_quadratica.csv', '06_tempo_resumo.csv',
                     '06_tempo_repeticoes.csv'):
        with (out/'tables'/filename).open(encoding='utf-8', newline='') as stream:
            assert len(list(csv.DictReader(stream))) >= 4
    with (out/'logs'/'06_tempo_config.json').open(encoding='utf-8') as stream:
        config = json.load(stream)
    assert config['numero_rodadas'] == 7
    assert config['chamadas_por_rodada'] == 3
