"""Experimento 3 — custo de EF e EB em mínimos quadrados sintéticos.

Etapa 1: comparar Cholesky, LU, QR e SVD para resolver o passo EB.
Etapa 2: escolher um resolvedor com base no tempo de execução e nas
condições de precisão, e comparar EF com EB selecionado.
Todas as medições usam ||grad f|| <= tol.

A comparação usa h_EF = 1.8/L e h_EB = 1, com L=kappa e m=1;
compara custo para otimizar, NÃO erro de integração no mesmo tempo físico.

Executar: python -m src.experiments.exp3_performance --piloto
"""
from __future__ import annotations

import argparse
from contextlib import redirect_stdout
from io import StringIO
import os
import platform
import sys
from time import perf_counter

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import scipy

from src.methods.linear_implicit import prepare_implicit, iterate_until_tolerance
from src.output import folders, csv_write, json_write, png
from src.problems.least_squares import make_problem, INIT_MODE_PRESENTATION

EF_METHODS = ('EF-direto', 'EF-Gram')
EB_BACKENDS = ('Cholesky', 'LU', 'QR', 'SVD')
PLOT_LABEL = {**{name: name for name in EF_METHODS},
              **{name: 'EB-' + name for name in EB_BACKENDS}}


def _scenario_title(scenario):
    # Rótulo matemático legível, sem alterar o identificador dos dados.
    item = INIT_MODE_PRESENTATION[scenario]
    return f"{item['titulo']}\n{item['formula_latex']}"


def _plot_scenarios(scenarios):
    """Mostra somente os modos extremos quando presentes.

    Todas as condições iniciais continuam no benchmark e nos CSVs.
    """
    return ('extremos',) if 'extremos' in scenarios else (scenarios[0],)


def _scenario_info(scenario):
    item = INIT_MODE_PRESENTATION[scenario]
    return dict(condicao_inicial=item['titulo'],
                composicao_espectral=item['formula_texto'])


def _dispersion(values):
    a = np.asarray(values, dtype=float)
    mid = float(np.median(a))
    return mid, float(np.median(np.abs(a-mid))), float(a.min()), float(a.max())


def _prepared_run(problem, method, h, tol, max_steps):
    """Executa uma vez. Tempo de geração do problema fica fora do cronômetro."""
    if method == 'EF-direto':
        setup_seconds = 0.0
        gradient = problem.gradient
        step = lambda x, g: x - h*g
    elif method == 'EF-Gram':
        t0 = perf_counter()
        G, c = problem.A.T @ problem.A, problem.A.T @ problem.b
        setup_seconds = perf_counter() - t0
        gradient = lambda x: G @ x - c
        step = lambda x, g: x - h*g
    elif method in EB_BACKENDS:
        solver = prepare_implicit(problem.A, problem.b, h, method)
        setup_seconds = solver.factor_seconds
        # Mesmo monitoramento para todos os resolvedores de EB,
        # evitando favorecer os que já construíram a matriz de Gram.
        gradient = problem.gradient
        step = lambda x, g: solver.step(x)
    else:
        raise ValueError(f'Método desconhecido: {method}')

    result = iterate_until_tolerance(gradient, step, problem.x0,
                                     tol_grad=tol, max_steps=max_steps)
    x_final = result['x_final']
    return dict(
        preparacao_s=float(setup_seconds),
        laco_s=float(result['loop_seconds']),
        passos_s=float(result['step_seconds']),
        total_s=float(setup_seconds + result['loop_seconds']),
        iteracoes=int(result['iterations']),
        status=result['status'],
        avaliacoes_gradiente=int(result['n_grad']),
        gradiente_original_final=float(np.linalg.norm(problem.gradient(x_final))),
        erro_parametros=float(np.linalg.norm(x_final-problem.x_star)),
        f_final=float(problem.value(x_final)),
        erro='',
    )


def _max_implicit_residual(problem, h, n_steps, backend='Cholesky'):
    """Auditoria de TODOS os passos EB, fora do cronômetro do benchmark."""
    solver = prepare_implicit(problem.A, problem.b, h, backend)
    x = problem.x0.copy()
    const = h*(problem.A.T @ problem.b)
    Bnorm = 1+h*problem.kappa_hessian
    worst = 0.0
    for _ in range(n_steps):
        y = solver.step(x)
        residue = np.linalg.norm(y-x+h*problem.gradient(y))
        scale = Bnorm*np.linalg.norm(y)+np.linalg.norm(x+const)
        worst = max(worst, float(residue/max(scale, np.finfo(float).tiny)))
        x = y
    return worst


def _aggregate(raw, *, scenario, dimension, kappa, method, h, repeats, tol, problem):
    sample = [r for r in raw if (r['cenario'], r['dimension'], r['kappa_hessian'], r['metodo'])
              == (scenario, dimension, kappa, method)]
    if len(sample) != repeats:
        raise RuntimeError('Número incorreto de repetições')
    if len({r['status'] for r in sample}) != 1 or len({r['iteracoes'] for r in sample}) != 1:
        raise RuntimeError(f'Inconsistência entre repetições: {scenario}/{dimension}/{kappa}/{method}')
    status = sample[0]['status']
    failed = status == 'Solver Failure'

    def stats(key):
        return ('', '', '', '') if failed else _dispersion([s[key] for s in sample])

    preparation, preparation_mad, _, _ = stats('preparacao_s')
    loop, loop_mad, _, _ = stats('laco_s')
    steps, _, _, _ = stats('passos_s')
    total, total_mad, total_min, total_max = stats('total_s')
    residual = ''
    if method in EB_BACKENDS and not failed and status != 'Nonfinite':
        residual = _max_implicit_residual(problem, h, sample[-1]['iteracoes'], method)
        if residual > 1e-8:
            raise RuntimeError(f'Resíduo implícito muito alto: {residual}')

    return dict(
        cenario=scenario, **_scenario_info(scenario),
        dimension=dimension, m=problem.A.shape[0],
        kappa_hessian=kappa, cond_A=float(np.sqrt(kappa)), metodo=method,
        h=h, tol_grad=tol, repeticoes=repeats, status=status,
        iteracoes=sample[-1]['iteracoes'],
        gradiente_original_final=sample[-1]['gradiente_original_final'],
        erro_parametros=sample[-1]['erro_parametros'],
        f_final=sample[-1]['f_final'], f_estrela=float(problem.value(problem.x_star)),
        norma_ruido=problem.noise_norm,
        residuo_relativo_max_todos_passos=residual,
        preparacao_mediana_s=preparation, preparacao_mad_s=preparation_mad,
        laco_mediana_s=loop, laco_mad_s=loop_mad,
        passos_mediana_s=steps, total_mediana_s=total,
        total_mad_s=total_mad, total_min_s=total_min, total_max_s=total_max,
        observacao=sample[-1]['erro'],
    )


def benchmark_instance(problem, kappa, dimension, tol, max_steps, repeats, *,
                       h_eb=1.0, backend_eb='Cholesky', methods=None):
    """Mede as estratégias especificadas, com aquecimento e ordem intercalada."""
    if methods is None:
        if backend_eb not in EB_BACKENDS:
            raise ValueError(f'Resolvedor EB inválido: {backend_eb}')
        methods = (('EF-direto', 1.8/kappa), ('EF-Gram', 1.8/kappa),
                   (backend_eb, h_eb))
    methods = tuple(methods)
    if len(set(m for m, _ in methods)) != len(methods):
        raise ValueError('Estratégias repetidas')
    for method, h in methods:
        try:
            _prepared_run(problem, method, h, tol, max_steps)
        except (np.linalg.LinAlgError, RuntimeError, FloatingPointError, ValueError):
            pass

    raw = []
    for repetition in range(1, repeats+1):
        order = methods[(repetition-1) % len(methods):] + methods[:(repetition-1) % len(methods)]
        for execution_order, (method, h) in enumerate(order, start=1):
            try:
                result = _prepared_run(problem, method, h, tol, max_steps)
            except (np.linalg.LinAlgError, RuntimeError, FloatingPointError, ValueError) as exc:
                result = dict(preparacao_s='', laco_s='', passos_s='', total_s='',
                              iteracoes=0, status='Solver Failure', avaliacoes_gradiente=0,
                              gradiente_original_final='', erro_parametros='', f_final='',
                              erro=f'{type(exc).__name__}: {exc}')
            raw.append(dict(cenario=problem.init_mode,
                            **_scenario_info(problem.init_mode), dimension=dimension,
                            m=problem.A.shape[0], kappa_hessian=kappa, metodo=method,
                            h=h, repeticao=repetition, ordem_na_rodada=execution_order,
                            **result))

    summaries = [_aggregate(raw, scenario=problem.init_mode,
                            dimension=dimension, kappa=kappa, method=method,
                            h=h, repeats=repeats, tol=tol, problem=problem)
                 for method, h in methods]
    return summaries, raw


def select_eb_backend(eb_rows, *, tol=1e-6, residual_threshold=1e-8):
    """Escolhe um único resolvedor entre os EB válidos em TODAS as instâncias.

    Critério: menor média geométrica das razões de tempo relativo ao
    resolvedor EB mais rápido de cada instância. Cada instância recebe
    o mesmo peso, independentemente da escala dos tempos.
    """
    keys = {(r['cenario'], r['dimension'], r['kappa_hessian']) for r in eb_rows}
    if not keys:
        raise ValueError('Sem instâncias para selecionar o resolvedor')
    index = {(r['cenario'], r['dimension'], r['kappa_hessian'], r['metodo']): r
             for r in eb_rows}
    if len(index) != len(eb_rows):
        raise ValueError('Instâncias EB duplicadas')
    ratios = {name: [] for name in EB_BACKENDS}
    wins = {name: 0 for name in EB_BACKENDS}
    valid = {name: True for name in EB_BACKENDS}
    maxima = {name: 0.0 for name in EB_BACKENDS}
    for scenario, n, kappa in sorted(keys):
        candidates = {}
        for name in EB_BACKENDS:
            row = index.get((scenario, n, kappa, name))
            if row is None:
                valid[name] = False
                continue
            residual = row['residuo_relativo_max_todos_passos']
            good = (row['status'] == 'Converged' and residual != ''
                    and float(residual) <= residual_threshold
                    and float(row['gradiente_original_final']) <= tol * (1+1e-8)
                    and float(row['total_mediana_s']) > 0)
            if not good:
                valid[name] = False
                continue
            maxima[name] = max(maxima[name], float(residual))
            candidates[name] = float(row['total_mediana_s'])
        if candidates:
            fastest = min(candidates.values())
            for name, duration in candidates.items():
                ratios[name].append(duration / fastest)
            fastest_name = min(EB_BACKENDS, key=lambda name: (candidates.get(name, float('inf')), EB_BACKENDS.index(name)))
            wins[fastest_name] += 1
    scores = {}
    for name in EB_BACKENDS:
        if valid[name] and len(ratios[name]) == len(keys):
            scores[name] = float(np.exp(np.mean(np.log(ratios[name]))))
    if not scores:
        raise RuntimeError('Nenhum resolvedor EB satisfez convergência e resíduo em toda a grade')
    best = min(EB_BACKENDS, key=lambda name: (scores.get(name, float('inf')), EB_BACKENDS.index(name)))
    table = []
    for name in EB_BACKENDS:
        table.append(dict(resolvedor=name, instancias=len(keys),
                          elegivel=name in scores, vitorias_locais=wins[name],
                          razao_geometrica_para_mais_rapido=scores.get(name, ''),
                          razao_mediana_para_mais_rapido=(float(np.median(ratios[name]))
                                                         if ratios[name] else ''),
                          residuo_maximo=maxima[name] if ratios[name] else '',
                          selecionado=name == best))
    return best, table


def _solvers_figure(eb_rows, selection, out):
    """Resumo visual único dos tempos relativos, mantendo a tabela completa."""
    names = [row['resolvedor'] for row in selection]
    labels = [f'EB-{name}' for name in names]
    values = [row['razao_geometrica_para_mais_rapido'] for row in selection]
    fig, ax = plt.subplots(figsize=(7.2, 3.8))
    positions = np.arange(len(names))
    bars = ax.barh(positions, [float(v) if v != '' else 0.0 for v in values])
    for i, (bar, value, row) in enumerate(zip(bars, values, selection)):
        if value != '':
            ax.text(float(value)+0.03, i, f'{float(value):.2f}×' + ('  (selecionado)' if row['selecionado'] else ''),
                    ha='left', va='center', fontsize=10)
        else:
            ax.text(.03, i, 'Não elegível', ha='left', va='center')
    ax.set_yticks(positions, labels)
    ax.invert_yaxis()
    ax.set_xlabel('Média geométrica do tempo / melhor tempo EB por instância')
    ax.set_title('Seleção preliminar do resolvedor implícito')
    ax.set_xlim(0, max(1.2, max((float(v) for v in values if v != ''), default=1)*1.35))
    ax.grid(axis='x', alpha=.2)
    fig.tight_layout()
    png(fig, out['figures']/'00_comparacao_resolvedores_eb.png')

def _lookup(rows, *, scenario, n, kappa, method):
    return next(r for r in rows if r['cenario'] == scenario and r['dimension'] == n
                and r['kappa_hessian'] == kappa and r['metodo'] == method)


def _condition_figure(rows, out, dims, kappas, scenarios, eb_backend):
    """Número de atualizações em função do condicionamento."""
    n = max(dims)
    fig, axes = plt.subplots(1, len(scenarios), figsize=(7.3*len(scenarios), 4.6),
                             sharey=True, squeeze=False)
    for ax, scenario in zip(axes[0], scenarios):
        for method in ('EF-Gram', eb_backend):
            chosen = [_lookup(rows, scenario=scenario, n=n, kappa=k, method=method)
                      for k in kappas]
            x = np.asarray(kappas)
            y = np.array([r['iteracoes'] if r['status'] == 'Converged' else np.nan
                          for r in chosen], dtype=float)
            label = ('EF (direto/Gram)' if method == 'EF-Gram' else PLOT_LABEL[eb_backend])
            ax.plot(x, y, 'o-', label=label, linewidth=1.8)
            if np.isnan(y).any():
                ax.scatter(x[np.isnan(y)], [max(1, r['iteracoes'])
                           for r in chosen if r['status'] != 'Converged'],
                           marker='x', s=60)
        ax.set(xscale='log', yscale='log', xlabel=r'Condicionamento $\kappa(A^\mathsf{T}A)$',
               title=_scenario_title(scenario))
        ax.grid(alpha=.25, which='both')
    axes[0, 0].set_ylabel('Iterações até a tolerância')
    axes[0, -1].legend(fontsize=9)
    fig.suptitle(f'Iterações até a tolerância por condicionamento ($n={n}$)', y=0.99)
    fig.tight_layout()
    png(fig, out['figures']/'01_condicionamento_iteracoes.png')


def _dimension_figure(rows, out, dims, kappas, scenarios, tol, eb_backend):
    """Tempo total mediano = preparação + laço; não é tempo da EDO."""
    kappa = max(kappas)
    fig, axes = plt.subplots(1, len(scenarios), figsize=(7.3*len(scenarios), 4.6),
                             sharey=True, squeeze=False)
    for ax, scenario in zip(axes[0], scenarios):
        for method in (*EF_METHODS, eb_backend):
            chosen = [_lookup(rows, scenario=scenario, n=n, kappa=kappa, method=method)
                      for n in dims]
            ys = [1e3*r['total_mediana_s'] if r['status']=='Converged' else np.nan
                  for r in chosen]
            ax.plot(dims, ys, 'o-', linewidth=1.8, label=PLOT_LABEL[method])
        ax.set(xlabel='Dimensão $n$', title=_scenario_title(scenario), yscale='log')
        ax.set_xticks(dims)
        ax.grid(alpha=.25, which='both')
    axes[0, 0].set_ylabel('Tempo total mediano (ms)')
    axes[0, -1].legend(fontsize=9)
    fig.suptitle(rf'Tempo até $\|\nabla f\|\leq {tol:g}$ ($\kappa={kappa:g}$)', y=0.99)
    fig.tight_layout()
    png(fig, out['figures']/'02_dimensao_tempo.png')


def _advantage_figure(rows, out, dims, kappas, scenarios, eb_backend, plot_scenarios=None):
    """Heatmap da razão EF-Gram/EB selecionado; vazios não são vitórias."""
    from matplotlib.colors import TwoSlopeNorm
    comparison = []
    if plot_scenarios is None:
        plot_scenarios = _plot_scenarios(scenarios)
    fig, axes = plt.subplots(1, len(plot_scenarios), figsize=(7.0*len(plot_scenarios), 4.8),
                             squeeze=False)
    matrices = {}
    for scenario in scenarios:
        ratios = np.full((len(dims), len(kappas)), np.nan)
        for i, n in enumerate(dims):
            for j, kappa in enumerate(kappas):
                ef = _lookup(rows, scenario=scenario, n=n, kappa=kappa, method='EF-Gram')
                eb = _lookup(rows, scenario=scenario, n=n, kappa=kappa, method=eb_backend)
                valid = ef['status'] == eb['status'] == 'Converged'
                ratio = ef['total_mediana_s']/eb['total_mediana_s'] if valid else None
                comparison.append(dict(cenario=scenario, **_scenario_info(scenario),
                    dimension=n, kappa_hessian=kappa,
                    status_EF=ef['status'], status_EB=eb['status'],
                    iteracoes_EF=ef['iteracoes'], iteracoes_EB=eb['iteracoes'],
                    T_EF_mediana_s=ef['total_mediana_s'],
                    T_EB_mediana_s=eb['total_mediana_s'], resolvedor_EB=eb_backend,
                    razao_EF_div_EB=ratio if valid else ''))
                if valid:
                    ratios[i, j] = np.log2(ratio)
        matrices[scenario] = ratios

    observed = [np.abs(matrices[c][np.isfinite(matrices[c])]) for c in plot_scenarios]
    nonempty = [a for a in observed if len(a)]
    radius = max(1., max(float(a.max()) for a in nonempty)) if nonempty else 1.
    norm = TwoSlopeNorm(vmin=-radius, vcenter=0, vmax=radius)
    for ax, scenario in zip(axes[0], plot_scenarios):
        values = matrices[scenario]
        image = ax.imshow(values, aspect='auto', norm=norm, cmap='coolwarm')
        ax.set_xticks(range(len(kappas)), [f'{k:g}' for k in kappas])
        ax.set_yticks(range(len(dims)), [str(n) for n in dims])
        ax.set(xlabel=r'Condicionamento $\kappa(A^\mathsf{T}A)$',
               ylabel='Dimensão $n$', title=_scenario_title(scenario))
        for i in range(len(dims)):
            for j in range(len(kappas)):
                value = values[i, j]
                ax.text(j, i, 'NC' if np.isnan(value) else f'{2**value:.2f}×',
                        ha='center', va='center', fontsize=9)
    fig.suptitle(f'Razão de tempos EF-Gram / EB-{eb_backend} (>1 favorece EB)', y=.99)
    fig.subplots_adjust(top=.76, bottom=.15, left=.16, right=.84)
    cax = fig.add_axes([.87, .23, .024, .51])
    fig.colorbar(image, cax=cax, label=r'$\log_2(T_{EF}/T_{EB})$')
    png(fig, out['figures']/'03_razao_tempos_ef_eb.png')
    csv_write(out['tables']/'03_comparacao_tempo_ef_eb.csv', comparison)
    return comparison


def _environment():
    buff = StringIO()
    with redirect_stdout(buff):
        np.__config__.show()
    return dict(python=sys.version.split()[0], numpy=np.__version__,
                scipy=scipy.__version__, matplotlib=matplotlib.__version__,
                plataforma=platform.platform(), cpu_count=os.cpu_count(),
                openblas_threads=os.environ.get('OPENBLAS_NUM_THREADS'),
                omp_threads=os.environ.get('OMP_NUM_THREADS'),
                mkl_threads=os.environ.get('MKL_NUM_THREADS'),
                biblioteca_numerica=buff.getvalue())


def main(dimensions=(20,60,120), kappas=(10,100,1000), repeats=5,
         tol=1e-6, max_steps=100000, scenarios=('extremos','multimodal'),
         output_root=None, h_eb=1.0):
    if repeats < 2 or not np.isfinite(h_eb) or h_eb <= 0:
        raise ValueError('Requer pelo menos duas repetições e h_EB>0')
    dimensions = tuple(sorted(set(map(int, dimensions))))
    kappas = tuple(sorted(set(map(float, kappas))))
    scenarios = tuple(dict.fromkeys(scenarios))
    if not dimensions or not kappas or any(n<2 for n in dimensions) or any(k<1 or not np.isfinite(k) for k in kappas):
        raise ValueError('Grade inválida')
    if not scenarios or any(c not in ('extremos', 'multimodal') for c in scenarios):
        raise ValueError('Cenários inválidos')
    if tol <= 0 or max_steps < 0:
        raise ValueError('Tolerância e orçamento inválidos')

    out = folders('exp3_performance', root=output_root)
    # Não reutilizar gráficos ou razões de uma execução anterior se a
    # seleção atual falhar ou for interrompida.
    for folder, names in (
        ('figures', ('00_comparacao_resolvedores_eb.png',
                     '01_condicionamento_iteracoes.png',
                     '02_dimensao_tempo.png', '03_razao_tempos_ef_eb.png')),
        ('tables', ('00_comparacao_resolvedores_eb.csv',
                    '00_tempos_resolvedores_eb.csv',
                    '00_selecao_resolvedor_eb.csv',
                    '01_benchmark_completo.csv',
                    '02_tempos_repeticoes.csv',
                    '03_comparacao_tempo_ef_eb.csv')),
    ):
        for name in names:
            (out[folder] / name).unlink(missing_ok=True)
    problems = {}
    eb_rows, eb_raw = [], []
    for scenario in scenarios:
        for n in dimensions:
            for kappa in kappas:
                problem = make_problem(n=n, kappa=kappa, seed=2026, init_mode=scenario)
                if np.linalg.norm(problem.gradient(problem.x_star)) > 1e-8:
                    raise RuntimeError('Minimizador analítico inconsistente')
                problems[scenario, n, kappa] = problem
                summary, samples = benchmark_instance(
                    problem, kappa, n, tol, max_steps, repeats, h_eb=h_eb,
                    methods=tuple((name, h_eb) for name in EB_BACKENDS))
                eb_rows.extend(summary)
                eb_raw.extend(samples)
                for r in summary:
                    print(f'SELEÇÃO {scenario:9} n={n:>3} κ={kappa:>6g} '
                          f'{PLOT_LABEL[r["metodo"]]:<11} k={r["iteracoes"]:>6} {r["status"]}')

    csv_write(out['tables']/'00_comparacao_resolvedores_eb.csv', eb_rows)
    csv_write(out['tables']/'00_tempos_resolvedores_eb.csv', eb_raw)
    # Se todos falharem no teto muito curto, registrar a situação sem
    # declarar um vencedor artificial. A seleção normal exige sucesso.
    if not any(r['status'] == 'Converged' for r in eb_rows):
        backend = None
        selection = [dict(resolvedor=name, instancias=len(problems),
                          elegivel=False, vitorias_locais=0,
                          razao_geometrica_para_mais_rapido='',
                          razao_mediana_para_mais_rapido='',
                          residuo_maximo='', selecionado=False)
                     for name in EB_BACKENDS]
    else:
        backend, selection = select_eb_backend(eb_rows, tol=tol)
    csv_write(out['tables']/'00_selecao_resolvedor_eb.csv', selection)
    _solvers_figure(eb_rows, selection, out)
    if backend is None:
        json_write(out['logs']/'config.json', dict(
            dimensions=list(dimensions), kappas=list(kappas),
            scenarios=list(scenarios), repeats=repeats,
            resolvedor_EB_selecionado=None,
            motivo='Nenhum resolvedor convergiu à tolerância na grade testada; '
                   'a razão EF/EB não foi calculada.'))
        raise RuntimeError(
            'Não há resolvedor EB válido para gerar a razão EF/EB. '
            'Revise a tolerância ou aumente --max-passos; '
            'não será escolhida uma fatoração por padrão.')

    # Seleção automática: o vencedor calculado na etapa 1 é usado em
    # TODAS as instâncias da comparação, nos CSVs e nos gráficos.
    measured_backend = backend
    rows, raw = [], []
    for scenario in scenarios:
        for n in dimensions:
            for kappa in kappas:
                problem = problems[scenario, n, kappa]
                summary, samples = benchmark_instance(
                    problem, kappa, n, tol, max_steps, repeats,
                    h_eb=h_eb, backend_eb=measured_backend)
                rows.extend(summary)
                raw.extend(samples)
                for r in summary:
                    print(f'COMPARAÇÃO {scenario:9} n={n:>3} κ={kappa:>6g} '
                          f'{PLOT_LABEL[r["metodo"]]:<11} k={r["iteracoes"]:>6} {r["status"]}')

    csv_write(out['tables']/'01_benchmark_completo.csv', rows)
    csv_write(out['tables']/'02_tempos_repeticoes.csv', raw)
    json_write(out['logs']/'config.json', dict(
        dimensions=list(dimensions), kappas=list(kappas), repeats=repeats,
        scenarios=list(scenarios), cenario_graficos=list(_plot_scenarios(scenarios)),
        condicoes_iniciais={c: _scenario_info(c) for c in scenarios},
        seed=2026, tol_grad=tol, max_steps=max_steps,
        h_EF='1.8/kappa', h_EB=h_eb, metodos_EB_avaliados=list(EB_BACKENDS),
        resolvedor_EB_selecionado=backend,
        resolvedor_EB_comparacao=measured_backend,
        criterio_selecao='Menor média geométrica das razões tempo / mais rápido por instância; '
                           'exige tolerância e resíduo relativo <= 1e-8 em toda a grade',
        metodos_comparados=[*EF_METHODS, measured_backend], ambiente=_environment(),
        notas=[
          'As duas condições iniciais integram as medições; somente modos extremos aparecem nos gráficos principais.',
          'Mesmas instâncias nas duas etapas; escolha descritiva, não validação externa.',
          'O nome do melhor resolvedor é relativo à grade e à máquina, não universal.',
          'Cada resolvedor EB tem o mesmo monitoramento do gradiente original.',
          'EF-direto calcula A.T@(A@x-b); EF-Gram pré-computa G=A.T@A.',
          'EB: fatoração prévia e solução de sistemas reaproveitadas em cada passo.',
          'Passos distintos: comparação de custo até tolerância, não erro de integração.',
          'Tempo total = preparação + laço; dados sintéticos gerados antes do cronômetro.',
          'Resíduos dos passos EB auditados separadamente e fora do cronômetro.',
          'NC ou Max Steps não são divergência matemática.',
          'Medianas dependem do hardware; repetir na máquina do TCC.',
        ]))
    # A condição multimodal permanece nos CSVs, mas não duplica as figuras.
    plot_scenarios = _plot_scenarios(scenarios)
    _condition_figure(rows, out, dimensions, kappas, plot_scenarios, measured_backend)
    _dimension_figure(rows, out, dimensions, kappas, plot_scenarios, tol, measured_backend)
    comparison = _advantage_figure(rows, out, dimensions, kappas, scenarios,
                                    measured_backend, plot_scenarios=plot_scenarios)
    for legacy in ('02_decomposicao_custo_solver.png', '03_dimensao_tempo.png',
                   '04_vantagem_tempo_total.png'):
        (out['figures']/legacy).unlink(missing_ok=True)
    return rows, comparison

def _values_arg(value, kind):
    try:
        result = tuple(kind(s.strip()) for s in value.split(',') if s.strip())
        if not result:
            raise ValueError('lista vazia')
        return result
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--piloto', action='store_true', help='grade menor e duas repetições')
    parser.add_argument('--dimensoes', type=lambda s: _values_arg(s, int))
    parser.add_argument('--kappas', type=lambda s: _values_arg(s, float))
    parser.add_argument('--repeticoes', type=int)
    parser.add_argument('--max-passos', type=int, default=100000)
    parser.add_argument('--passo-eb', type=float, default=1.0)
    parser.add_argument('--cenario', choices=('ambos','extremos','multimodal'), default='ambos',
                        help='ambos: mede os dois cenários e exibe somente os modos extremos nos gráficos')
    args = parser.parse_args()
    dims = args.dimensoes if args.dimensoes is not None else ((8,16) if args.piloto else (20,60,120))
    kappas = args.kappas if args.kappas is not None else ((10,100) if args.piloto else (10,100,1000))
    reps = args.repeticoes if args.repeticoes is not None else (2 if args.piloto else 5)
    scenarios = ('extremos','multimodal') if args.cenario == 'ambos' else (args.cenario,)
    main(dimensions=dims, kappas=kappas, repeats=reps,
         max_steps=args.max_passos, scenarios=scenarios, h_eb=args.passo_eb)
