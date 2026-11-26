"""Mínimos quadrados: condicionamento, inconsistência e otimalidade."""
import numpy as np

from src.problems.least_squares import make_problem, INIT_MODE_PRESENTATION


def test_controlled_hessian_condition_number():
    for kappa in (1, 10, 100, 1000):
        p = make_problem(12, kappa, seed=123)
        np.testing.assert_allclose(np.linalg.cond(p.A.T @ p.A), kappa, rtol=1e-10, atol=1e-10)
        np.testing.assert_allclose(np.linalg.svd(p.A, compute_uv=False)[-1], 1, rtol=1e-10)


def test_inconsistent_data_and_known_minimizer():
    p = make_problem(12, 100, seed=123)
    residual = p.A @ p.x_star - p.b
    assert np.linalg.norm(residual) > .01  # o sistema Ax=b não tem solução exata
    np.testing.assert_allclose(p.A.T @ residual, 0, atol=1e-11)
    assert np.linalg.norm(p.gradient(p.x_star)) < 1e-11
    np.testing.assert_allclose(np.linalg.norm(p.x0-p.x_star), np.sqrt(2), atol=1e-12)
    np.testing.assert_allclose(p.hessian(p.x_star), p.A.T @ p.A)


def test_least_squares_gradient_by_finite_difference():
    p = make_problem(10, 50, seed=7)
    x = p.x0
    step = 1e-6
    for j in range(x.size):
        direction = np.eye(x.size)[j]
        finite_difference = (p.value(x+step*direction)-p.value(x-step*direction))/(2*step)
        np.testing.assert_allclose(finite_difference, p.gradient(x)[j], rtol=1e-7, atol=1e-7)


def test_distribuicao_espectral_das_condicoes_iniciais():
    """As duas configurações têm norma sqrt(2), mas composições diferentes."""
    n, kappa = 10, 100.0
    for mode in ('extremos', 'multimodal'):
        p = make_problem(n, kappa, seed=2026, init_mode=mode)
        eigenvalues, vectors = np.linalg.eigh(p.A.T @ p.A)
        assert eigenvalues[0] < eigenvalues[-1]
        coeficientes = np.abs(vectors.T @ (p.x0 - p.x_star))
        assert np.isclose(np.linalg.norm(coeficientes), np.sqrt(2.0))
        if mode == 'extremos':
            np.testing.assert_allclose(coeficientes[[0, -1]], [1.0, 1.0], atol=1e-10)
            np.testing.assert_allclose(coeficientes[1:-1], 0, atol=1e-10)
        else:
            np.testing.assert_allclose(coeficientes, np.sqrt(2.0/n), atol=1e-10)


def test_nomenclatura_explicita_dos_cenarios():
    assert INIT_MODE_PRESENTATION['extremos']['titulo'] == 'Modos espectrais extremos'
    assert INIT_MODE_PRESENTATION['multimodal']['titulo'] == 'Múltiplas componentes espectrais'
    assert 'sqrt(2/n)' in INIT_MODE_PRESENTATION['multimodal']['formula_texto']
