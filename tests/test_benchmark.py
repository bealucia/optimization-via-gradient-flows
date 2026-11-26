"""Contrato das medições: custos, repetições, resíduos e status sem ranking de tempos."""
import numpy as np

from src.problems.least_squares import make_problem
from src.experiments.exp3_performance import (benchmark_instance, _prepared_run,
                                                      EB_BACKENDS, select_eb_backend)


def test_paired_strategies_match_minimizer_and_tolerance():
    problem = make_problem(8, 10, seed=4)
    summaries, raw = benchmark_instance(problem, 10, 8, 1e-6, 1000, 2)
    assert len(summaries) == 3
    assert len(raw) == 6
    assert {r['metodo'] for r in summaries} == {
        'EF-direto', 'EF-Gram', 'Cholesky'}
    assert all(row['status'] == 'Converged' for row in summaries)
    assert all(row['gradiente_original_final'] <= 1e-6 + 1e-10 for row in summaries)
    assert len({r['iteracoes'] for r in summaries if r['metodo'].startswith('EF')}) == 1
    assert len({r['iteracoes'] for r in summaries if r['metodo'] in ('Cholesky',)}) == 1
    for row in raw:
        assert np.isclose(row['total_s'], row['preparacao_s'] + row['laco_s'],
                          rtol=1e-12, atol=1e-12)
        assert row['repeticao'] in (1, 2)
        assert 1 <= row['ordem_na_rodada'] <= 3
    for summary in summaries:
        if summary['metodo'] in ('Cholesky',):
            assert summary['residuo_relativo_max_todos_passos'] < 1e-10
        else:
            assert summary['residuo_relativo_max_todos_passos'] == ''


def test_explicit_preprocessing_is_measured_and_direct_has_none():
    p = make_problem(10, 20, seed=9)
    direct = _prepared_run(p, 'EF-direto', 1.8/20, 1e-6, 3000)
    gram = _prepared_run(p, 'EF-Gram', 1.8/20, 1e-6, 3000)
    assert direct['preparacao_s'] == 0
    assert gram['preparacao_s'] >= 0
    assert direct['iteracoes'] == gram['iteracoes']
    assert direct['status'] == gram['status'] == 'Converged'
    np.testing.assert_allclose(direct['gradiente_original_final'],
                               gram['gradiente_original_final'], atol=1e-10)


def test_max_steps_is_not_called_divergence():
    p = make_problem(8, 100, seed=4)
    sample = _prepared_run(p, 'EF-Gram', 1.8/100, tol=1e-12, max_steps=2)
    assert sample['status'] == 'Max Steps'
    assert sample['iteracoes'] == 2


def test_objective_final_and_equal_solution_quality():
    """Todas as estratégias atingem a mesma tolerância, sem comparar tempos de EDO."""
    p = make_problem(12, 50, seed=2026)
    vals = [_prepared_run(p, name, h, tol=1e-6, max_steps=5000)
            for name, h in [('EF-direto', 1.8/50),
                            ('EF-Gram', 1.8/50),
                            ('Cholesky', 1.0)]]
    assert all(v['status'] == 'Converged' for v in vals)
    assert all(v['gradiente_original_final'] <= 1e-6 for v in vals)
    assert all(v['f_final'] >= p.value(p.x_star)-1e-10 for v in vals)
    assert all(abs(v['f_final']-p.value(p.x_star)) < 1e-8 for v in vals)


def test_eb_step_size_is_configurable():
    p = make_problem(8, 30, seed=10)
    summaries, _ = benchmark_instance(p, 30, 8, 1e-6, 1000, 2, h_eb=0.5)
    eb = next(r for r in summaries if r['metodo'] == 'Cholesky')
    assert eb['h'] == 0.5
    assert eb['status'] == 'Converged'
    assert eb['residuo_relativo_max_todos_passos'] < 1e-10


def test_quatro_resolvedores_eb_com_mesma_tolerancia_e_residuos():
    problem = make_problem(8, 30, seed=4)
    methods = tuple((name, 1.) for name in EB_BACKENDS)
    summaries, raw = benchmark_instance(problem, 30, 8, 1e-6, 1000, 2,
                                         methods=methods)
    assert len(summaries) == 4 and len(raw) == 8
    assert {s['metodo'] for s in summaries} == set(EB_BACKENDS)
    assert all(s['status'] == 'Converged' for s in summaries)
    assert len({s['iteracoes'] for s in summaries}) == 1
    assert all(s['gradiente_original_final'] <= 1e-6 for s in summaries)
    assert all(s['residuo_relativo_max_todos_passos'] < 1e-10 for s in summaries)


def test_selecao_apenas_resolvedores_validos_e_relacoes_normalizadas():
    tempos={'Cholesky': 1.2, 'LU': 1.0, 'QR': 3., 'SVD': 5.}
    rows=[dict(cenario='extremos',dimension=8,kappa_hessian=10,
               metodo=method,status='Converged',
               residuo_relativo_max_todos_passos=1e-15,
               gradiente_original_final=1e-8,total_mediana_s=duration)
          for method,duration in tempos.items()]
    best, table=select_eb_backend(rows)
    assert best=='LU'
    assert [r for r in table if r['selecionado']][0]['razao_geometrica_para_mais_rapido']==1.0
    assert sum(r['vitorias_locais'] for r in table)==1
    rows[1]['residuo_relativo_max_todos_passos']=1e-3
    best, table=select_eb_backend(rows)
    assert best=='Cholesky'
    assert not next(r for r in table if r['resolvedor']=='LU')['elegivel']


def test_selecao_automatica_pode_escolher_qr_entre_duas_instancias():
    # O resolvedor vencedor NÃO deve estar fixado em Cholesky ou LU.
    instances = [('extremos', 8, 10), ('multimodal', 12, 100)]
    durations = {'Cholesky': [1.4, 1.3],
                 'LU': [1.2, 1.1],
                 'QR': [0.8, 0.7],
                 'SVD': [2.0, 1.9]}
    rows = []
    for j, (scenario, n, kappa) in enumerate(instances):
        for method in EB_BACKENDS:
            rows.append(dict(
                cenario=scenario, dimension=n, kappa_hessian=kappa,
                metodo=method, status='Converged',
                residuo_relativo_max_todos_passos=1e-15,
                gradiente_original_final=1e-9,
                total_mediana_s=durations[method][j]))
    chosen, ranking = select_eb_backend(rows)
    assert chosen == 'QR'
    assert next(row for row in ranking if row['selecionado'])['resolvedor'] == chosen
    assert sum(row['selecionado'] for row in ranking) == 1


def test_graficos_compactos_sem_descartar_cenario_complementar():
    from src.experiments.exp3_performance import _plot_scenarios
    assert _plot_scenarios(('extremos', 'multimodal')) == ('extremos',)
    assert _plot_scenarios(('multimodal', 'extremos')) == ('extremos',)
    assert _plot_scenarios(('multimodal',)) == ('multimodal',)
