"""Experimento 2 — contração, robustez e sensibilidade.

Quatro figuras principais: (03) perturbação inicial e sensibilidade,
(04) forçamento, (05) alteração da função objetivo e (06)
sensibilidade contínua/discreta. Ensaios anteriores permanecem auxiliares.
"""
import argparse
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from src.problems.strongly_convex import StronglyConvex
from src.problems.coupled_nonquadratic import CoupledNonQuadratic
from src.methods.euler import forward_euler, backward_euler
from src.output import folders, png, csv_write, json_write
from scipy.integrate import solve_ivp
from matplotlib.lines import Line2D


# Linguagem visual compatível com o Módulo 1:
# fundo branco, cores consistentes, legenda compartilhada e margens reservadas.
M2_COLORS = {
    'ef': '#2166ad',
    'eb': '#d27a1d',
    'eb_largo': '#07847b',
    'fluxo': '#bb2a34',
    'instavel': '#b3373a',
    'variacional': '#673aa6',
    'neutro': '#505050',
}


def _visual_m2():
    """Configuração tipográfica semelhante ao M1, sem alterar os cálculos."""
    plt.rcParams.update({
        'font.family': 'DejaVu Sans',
        'font.size': 10,
        'axes.titlesize': 11,
        'axes.labelsize': 10.5,
        'figure.facecolor': 'white',
        'axes.facecolor': 'white',
        'savefig.facecolor': 'white',
        'legend.frameon': False,
        'axes.edgecolor': '#313131',
    })


def _axis_m2(ax, *, logy=False):
    """Grade suave e eixo limpo, como na geometria e precisão do M1."""
    ax.spines[['top', 'right']].set_visible(False)
    ax.grid(which='major', color='0.72', alpha=.28, linewidth=.75)
    if logy:
        ax.grid(which='minor', axis='y', color='0.85', alpha=.16, linewidth=.50)
    ax.tick_params(axis='both', labelsize=9.5)


def _discrete_visible(values, *, threshold=0.):
    """Mantém somente valores estritamente positivos acima do corte indicado.

    Não substitui valores pequenos por um patamar falso. O CSV permanece integral.
    """
    v = np.asarray(values, dtype=float)
    return np.where(np.isfinite(v) & (v > threshold), v, np.nan)



def experiment_convergence(kappas=(10, 100), tol=1e-6, max_steps=12000,
                           mostrar_limite_auxiliar=True):
    """DIAGNÓSTICO AUXILIAR, não integrante das três figuras principais."""
    _visual_m2()
    out = folders('exp2_robustness_sensitivity')
    x0 = np.array([1., 1.])
    rows, traces = [], []
    fig, axes = plt.subplots(1, len(kappas), figsize=(12.4, 6.1),
                             squeeze=False, sharey=False)
    demo_traj = None
    demo_problem = None
    specs = (
        ('EF', 'EF, $h=1{,}8/L$', M2_COLORS['ef'], '-', 2.0),
        ('EB', 'EB, mesmo $h$', M2_COLORS['eb'], '--', 1.85),
        ('EB', 'EB, $h=1$', M2_COLORS['eb_largo'], '-', 2.15),
    )
    for j, (ax, kappa) in enumerate(zip(axes[0], kappas)):
        problem = StronglyConvex(float(kappa))
        h_exp = 1.8 / problem.L
        variants = (('EF', h_exp, specs[0]),
                    ('EB', h_exp, specs[1]),
                    ('EB', 1., specs[2]))
        counts = []
        for method, h, (_, label, color, linestyle, lw) in variants:
            trial = _trajectory(problem, method, x0, h, n_steps=max_steps,
                                tol_grad=tol)
            traj, info, norms, values, failure = (trial['X'], trial['info'],
                trial['g'], trial['f'], trial['falha'])
            row = dict(kappa=kappa, metodo=method, h=h,
                       caso=label, status=trial['status'],
                       iteracoes=info.get('iterations', ''), falha=failure,
                       grad_final='' if traj is None else float(norms[-1]),
                       f_final='' if traj is None else float(values[-1]),
                       numero_aumentos_f='' if traj is None else int(np.count_nonzero(np.diff(values)>1e-12)),
                       grad_evals=info.get('grad_evals', ''),
                       hess_evals=info.get('hess_evals', ''),
                       linear_solves=info.get('linear_solves', ''),
                       inner_iterations=info.get('inner_iterations', ''),
                       max_implicit_residual=info.get('max_implicit_residual', ''))
            rows.append(row)
            if traj is None:
                counts.append('falhou')
                continue
            if info['status'] != 'Converged':
                print('Aviso: não convergiu:', row)
            xiter = np.arange(len(norms))
            ax.semilogy(xiter, _discrete_visible(norms),
                        linewidth=lw, color=color, linestyle=linestyle,
                        label=label, zorder=3)
            # Apenas o ponto final é destacado: nada de marcadores em 800 passos.
            if norms[-1] > 0:
                ax.plot(xiter[-1], norms[-1], 'o', color=color, markersize=4.3,
                        zorder=5)
            counts.append(str(len(norms)-1) if trial['status']=='Converged'
                          else f'>{len(norms)-1}')
            for k, (grad, fval) in enumerate(zip(norms, values)):
                traces.append(dict(kappa=kappa, metodo=method, caso=label,
                                   h=h, iteracao=k, grad_norm=float(grad),
                                   f=float(fval), distancia=float(np.linalg.norm(traj[k]))))
            if kappa == max(kappas) and method == 'EB' and h == 1:
                demo_traj, demo_problem = traj, problem
        ax.axhline(tol, color='0.39', ls=(0, (2, 2)), lw=1.35, zorder=1)
        ax.set_xlabel('Iteração externa $k$')
        ax.set_title(rf'({chr(97+j)}) $\kappa={kappa}$', pad=9, fontsize=11.5)
        # Nota quantitativa compacta no espaço livre, sem sobrepor as curvas.
        counts_text = (f'EF: {counts[0]}  |  EB mesmo h: {counts[1]}\n'
                       f'EB h=1: {counts[2]} iterações')
        ax.text(.97, .83, counts_text, transform=ax.transAxes,
                ha='right', va='top', fontsize=8.5, color='0.31',
                linespacing=1.5)
        _axis_m2(ax, logy=True)
    axes[0,0].set_ylabel(r'Norma do gradiente $\|\nabla f(x_k)\|_2$')
    fig.suptitle('Convergência na função não quadrática separável',
                 fontsize=14.5, y=.978)
    fig.text(.5, .920, r'Comparação por iteração externa; $h_{\mathrm{EF}}=1{,}8/L$',
             ha='center', va='center', fontsize=10, color='0.36')
    legend_handles = [
        Line2D([], [], color=c, lw=w, ls=ls, label=label)
        for (_, label, c, ls, w) in specs
    ]
    legend_handles.append(Line2D([], [], color='0.39', lw=1.35,
                          ls=(0, (2, 2)), label=rf'Tolerância $10^{{-6}}$'))
    fig.legend(handles=legend_handles, loc='lower center',
               bbox_to_anchor=(.5, .032), ncol=4, fontsize=9.1,
               columnspacing=1.5, handlelength=2.7)
    fig.subplots_adjust(left=.092, right=.985, bottom=.188, top=.810,
                        wspace=.22)
    png(fig, out['figures'] / 'auxiliares/convergencia_separavel.png')

    if demo_traj is not None and mostrar_limite_auxiliar:
        h = 1.
        q = 1/(1+h*demo_problem.m)
        k = np.arange(len(demo_traj))
        observed = np.linalg.norm(demo_traj, axis=1)
        bound = np.linalg.norm(demo_traj[0])*q**k
        fig, ax = plt.subplots(figsize=(7.6, 4.7))
        ax.semilogy(k, observed, 'o-', ms=3.5,
                    color=M2_COLORS['eb'], label='EB: distância observada')
        ax.semilogy(k, bound, '--', color='0.35',
                    label=rf'Limite teórico: $(1+hm)^{{-k}}$, $m={demo_problem.m:g}$')
        ax.set(xlabel='Iteração externa $k$',
               ylabel=r'Distância $\|x_k-x^*\|_2$',
               title='Contração de Euler backward e limite de convexidade forte')
        _axis_m2(ax, logy=True)
        ax.legend()
        fig.tight_layout()
        png(fig, out['figures'] / 'auxiliares/limite_contracao.png')
        if np.any(observed > bound + 1e-8):
            print('Aviso: estimativa de contração não satisfeita dentro da margem numérica.')

    csv_write(out['tables'] / 'auxiliares/convergencia_separavel_resumo.csv', rows)
    csv_write(out['tables'] / 'auxiliares/convergencia_separavel_trajetorias.csv', traces)
    json_write(out['logs'] / 'auxiliares/convergencia_separavel_config.json', dict(kappas=list(kappas), x0=x0.tolist(),
               tol_grad=tol, max_steps=max_steps, funcao='strongly_convex',
               epsilon=.25, m=.75,
               observacao='Compara otimização por iteração; horizontes temporais diferem.' ))
    print('Módulo 2 concluído:', out['figures'].parent)
    return rows



METHOD_NAMES = {'EF': 'Euler forward', 'EB': 'Euler backward'}


def _trajectory(problem, method, x0, h, *, n_steps, tol_grad=None):
    """Uma chamada controlada; exceções entram no CSV com status explícito."""
    try:
        if method == 'EF':
            X, info = forward_euler(problem.gradient, np.asarray(x0, dtype=float),
                                    float(h), int(n_steps), tol_grad=tol_grad)
        elif method == 'EB':
            X, info = backward_euler(problem.gradient, problem.hessian,
                                     np.asarray(x0, dtype=float), float(h),
                                     int(n_steps), tol_grad=tol_grad,
                                     inner_tol=1e-12, max_newton=15)
        else:
            raise ValueError(f'Método desconhecido: {method}')
        X = np.asarray(X, dtype=float)
        if X.ndim != 2 or X.shape[1] != 2 or not np.isfinite(X).all():
            raise FloatingPointError('Trajetória inválida')
        if tol_grad is None and len(X) != n_steps + 1:
            raise RuntimeError('Comprimento incompatível com passos fixos')
        f = np.asarray([problem.value(x) for x in X], dtype=float)
        g = np.asarray([np.linalg.norm(problem.gradient(x)) for x in X], dtype=float)
        return {'status': str(info.get('status')), 'X': X, 'f': f, 'g': g,
                'info': info, 'falha': ''}
    except (ValueError, RuntimeError, FloatingPointError, np.linalg.LinAlgError,
            OverflowError) as exc:
        inner_failure = (method == 'EB' and
                         (str(exc).startswith('EB:') or isinstance(exc, np.linalg.LinAlgError)))
        return {'status': 'Falha solver interno' if inner_failure else 'Falha numérica',
                'X': None, 'f': None, 'g': None,
                'info': {}, 'falha': f'{type(exc).__name__}: {exc}'}


def _summary(problem, method, label, h, trial, *, kappa, x0_name, regime,
             tol_grad=None):
    """Métricas com mesma chave para todos os estados, inclusive falhas."""
    f = trial['f']
    info = trial['info']
    return dict(ensaio=regime, kappa=float(kappa), x0_nome=x0_name,
                metodo=method, estrategia=label, h=float(h),
                limite_suficiente_ef=2/problem.L,
                tol_grad='' if tol_grad is None else tol_grad,
                status=trial['status'], falha=trial['falha'],
                iteracoes=info.get('iterations', ''),
                grad_final='' if trial['g'] is None else float(trial['g'][-1]),
                f_inicial='' if f is None else float(f[0]),
                f_final='' if f is None else float(f[-1]),
                numero_aumentos_f='' if f is None else int(np.count_nonzero(np.diff(f) > 1e-11)),
                maior_aumento_f='' if f is None else float(max(0., np.max(np.diff(f)))) if len(f) > 1 else 0.,
                grad_evals=info.get('grad_evals', ''),
                hess_evals=info.get('hess_evals', ''),
                linear_solves=info.get('linear_solves', ''),
                inner_iterations=info.get('inner_iterations', ''),
                max_implicit_residual=info.get('max_implicit_residual', ''))


def experiment_dissipation(*, piloto=False):
    """Figura principal 01: descida discreta e dependência da escolha do passo.

    Comparação por iteração externa: os passos NÃO representam os mesmos tempos.
    A faixa de EB omite valores positivos <= 1e-14, sem impor platôs fictícios;
    a curva EF crescente é cortada SOMENTE na representação, com aviso.
    CSVs mantêm todos os valores calculados.
    """
    _visual_m2()
    out = folders('exp2_robustness_sensitivity')
    problem = StronglyConvex(100.)
    x0 = np.array([1., 1.])
    L = problem.L
    n_steps = 20 if piloto else 40
    variations = [('EF', .5/L, 'EF: $h=0{,}5/L$'),
                  ('EF', 1.8/L, 'EF: $h=1{,}8/L$'),
                  ('EF', 2.2/L, 'EF: $h=2{,}2/L$'),
                  ('EB', 1.8/L, 'EB: $h=1{,}8/L$'),
                  ('EB', 1., 'EB: $h=1$'),
                  ('EB', 4., 'EB: $h=4$')]
    line_styles = {
        ('EF', 0): (M2_COLORS['ef'], '-', 1.9),
        ('EF', 1): ('#d27a1d', '-', 1.9),
        ('EF', 2): (M2_COLORS['instavel'], '-', 2.2),
        ('EB', 3): (M2_COLORS['eb'], '--', 1.9),
        ('EB', 4): (M2_COLORS['eb_largo'], '--', 2.0),
        ('EB', 5): ('#673aa6', '--', 2.0),
    }
    rows, histories, plotdata = [], [], {}
    for idx, (method, h, label) in enumerate(variations):
        trial = _trajectory(problem, method, x0, h, n_steps=n_steps)
        rows.append(_summary(problem, method, label, h, trial,
                             kappa=100, x0_name='(1,1)', regime='dissipacao'))
        if trial['X'] is None:
            continue
        for j, (fx, gx) in enumerate(zip(trial['f'], trial['g'])):
            histories.append(dict(kappa=100, metodo=method, estrategia=label,
                                  h=float(h), iteracao=j, tempo_simulado=j*h,
                                  f=float(fx), grad_norm=float(gx),
                                  delta_f='' if j == 0 else float(fx-trial['f'][j-1])))
        plotdata[idx] = np.asarray(trial['f'], dtype=float)

    fig, (ax_ef, ax_eb) = plt.subplots(1, 2, figsize=(12.4, 6.0), sharex=True)
    handles = []
    for idx, (method, h, label) in enumerate(variations):
        if idx not in plotdata:
            continue
        ax = ax_ef if method == 'EF' else ax_eb
        color, linestyle, lw = line_styles[(method, idx)]
        values = plotdata[idx]
        # Não há transformação dos dados; só uma janela de exibição explícita.
        cutoff = 0. if method == 'EF' else 1e-14
        line, = ax.semilogy(np.arange(len(values)),
                            _discrete_visible(values, threshold=cutoff),
                            color=color, linestyle=linestyle, linewidth=lw,
                            label=label, zorder=3)
        handles.append(line)
    # Escala comum não é apropriada: EF fora da condição suficiente pode
    # crescer várias ordens de grandeza e achatar os casos de descida.
    # O gráfico assinala expressamente o recorte; nenhum dado é truncado no CSV.
    ax_ef.set_ylim(7e-2, 1e3)
    ax_eb.set_ylim(1e-14, 1.2e2)
    ax_ef.set_title('(a) Euler forward: descida depende de $h$',
                    fontsize=11.4, pad=10)
    ax_eb.set_title('(b) Euler backward: descida para os passos testados',
                    fontsize=11.4, pad=10)
    for ax in (ax_ef, ax_eb):
        ax.set_xlim(0, n_steps)
        ax.set_xlabel('Iteração externa $k$')
        _axis_m2(ax, logy=True)
    ax_ef.set_ylabel(r'$f(x_k)-f(x^*)$ (escala logarítmica)')

    # Anotação explícita da curva crescente, omitida acima da janela.
    # Não atribuímos 'divergência universal' a h > 2/L: é observação do ensaio.
    if 2 in plotdata:
        f_end = float(plotdata[2][-1])
        ax_ef.text(.97, .95,
                   rf'$h=2{{,}}2/L$: $f_{{{n_steps}}}\approx {f_end:.1e}$'
                   '\n(crescimento fora da escala)',
                   transform=ax_ef.transAxes, ha='right', va='top',
                   fontsize=8.6, color=M2_COLORS['instavel'])
    # Rótulo discreto para a faixa truncada sem produzir falsos platôs.
    ax_eb.text(.98, .06, r'Valores $\leq 10^{-14}$ não exibidos',
               transform=ax_eb.transAxes, fontsize=8.1,
               color='.38', ha='right', va='bottom')

    fig.suptitle('Dissipação na função não quadrática separável',
                 fontsize=14.5, y=.978)
    fig.text(.5, .925,
             rf'$\kappa=100$, $L={L:g}$; $N={n_steps}$ iterações; '
             r'Comparação por iteração; $h<2/L$ garante descida de EF',
             fontsize=9.8, ha='center', va='center', color='.37')
    fig.legend(handles, [l.get_label() for l in handles],
               loc='lower center', bbox_to_anchor=(.5, .033),
               ncol=3, fontsize=9.0, columnspacing=2.3, handlelength=2.6)
    fig.subplots_adjust(left=.085, right=.985, bottom=.210,
                        top=.800, wspace=.25)
    png(fig, out['figures']/'01_separavel_dissipacao.png')
    csv_write(out['tables']/'01_separavel_dissipacao_resumo.csv', rows)
    csv_write(out['tables']/'01_separavel_dissipacao_trajetorias.csv', histories)
    json_write(out['logs']/'01_separavel_dissipacao_config.json', {
        'problema':'StronglyConvex', 'kappa':100, 'm':problem.m, 'L':L,
        'x0':x0.tolist(), 'passos_fixos':n_steps,
        'estrategias':[{'metodo':m, 'h':h, 'rotulo':lab} for m,h,lab in variations],
        'nota':'EF: 0<h<2/L é suficiente para descida global; h>=2/L não implica falha universal.',
        'visualizacao':'EF e EB em painéis; o limite vertical de EF recorta apenas a curva crescente com anotação; valores EB <=1e-14 omitidos apenas do gráfico, sem patamar artificial; CSV integral. Os passos representam tempos físicos diferentes.'})
    return rows


def experiment_robustness(*, piloto=False):
    """Varia κ, x0 e estratégia; registra convergência, Max Steps e falha."""
    out = folders('exp2_robustness_sensitivity')
    kappas = (10, 100) if piloto else (10, 100, 1000)
    initial = {'positivo':np.array([1.,1.])}
    if not piloto:
        initial.update({'misto':np.array([-2.,.5]),
                        'negativo':np.array([1.5,-1.5])})
    tol = 1e-6
    max_steps = 4500 if piloto else 12000
    rows = []
    for kap in kappas:
        prob = StronglyConvex(float(kap))
        variants = [('EF',1.8/prob.L,'EF: estável 1,8/L'),
                    ('EF',2.2/prob.L,'EF: acima de 2/L'),
                    ('EB',1.8/prob.L,'EB: mesmo passo de EF'),
                    ('EB',1.,'EB: h=1'),
                    ('EB',4.,'EB: h=4')]
        for label,x0 in initial.items():
            for method,h,strategy in variants:
                trial = _trajectory(prob, method, x0, h, n_steps=max_steps,
                                    tol_grad=tol)
                row = _summary(prob, method, strategy, h, trial,
                               kappa=kap, x0_name=label, regime='robustez',
                               tol_grad=tol)
                row['max_steps'] = max_steps
                row['x0'] = repr(x0.tolist())
                rows.append(row)
    csv_write(out['tables']/'auxiliares/robustez_grade.csv', rows)
    json_write(out['logs']/'auxiliares/robustez_config.json', {
        'kappas':list(kappas), 'condicoes_iniciais':{k:v.tolist() for k,v in initial.items()},
        'tol_grad':tol, 'max_steps':max_steps, 'solver_EB':{'inner_tol':1e-12,
        'max_newton':15}, 'nota':'Falha e Max Steps são categorias diferentes de Converged.'})

    # Visual de estados com uma classe por combinação e anotação de razões.
    plotrows = [r for r in rows if r['x0_nome'] == 'positivo']
    methods = ['EF: estável 1,8/L','EF: acima de 2/L','EB: mesmo passo de EF',
               'EB: h=1','EB: h=4']
    labels = ('Converged','Max Steps','Falha solver interno','Falha numérica')
    mapping = {lab:i for i,lab in enumerate(labels)}
    values = np.array([[mapping.get(next(r for r in plotrows if r['kappa']==kap
                                         and r['estrategia']==method)['status'], 3)
                       for kap in kappas] for method in methods])
    from matplotlib.colors import ListedColormap, BoundaryNorm
    cmap = ListedColormap(['#3c9a87','#d7b04d','#d96a57','#9c5c8d'])
    fig,ax = plt.subplots(figsize=(7.5, 4.6))
    ax.imshow(values, aspect='auto', cmap=cmap, norm=BoundaryNorm([-.5,.5,1.5,2.5,3.5],4))
    ax.set_xticks(range(len(kappas)), [str(k) for k in kappas])
    ax.set_yticks(range(len(methods)), methods)
    ax.set_xlabel(r'Condicionamento nominal $\kappa$')
    ax.set_title('Robustez dos passos: condição inicial $(1,1)$')
    for i in range(len(methods)):
        for j in range(len(kappas)):
            text = ['Convergiu','Máx. passos','Falha interna','Falha num.'][values[i,j]]
            ax.text(j,i,text,ha='center',va='center',fontsize=8,
                    color='black' if values[i,j]<2 else 'white')
    fig.tight_layout()
    png(fig, out['figures']/'auxiliares/robustez_status.png')
    return rows


def experiment_accuracy(*, piloto=False):
    """Integração temporal em T fixo; referência DOP853 tolerâncias declaradas."""
    out = folders('exp2_robustness_sensitivity')
    p = StronglyConvex(100.)
    x0 = np.array([1.,1.])
    T = .05
    Ns = (20,40,80,160) if piloto else (20,40,80,160,320,640)
    solution = solve_ivp(lambda t,x:-p.gradient(x), (0,T), x0, method='DOP853',
                         rtol=2e-13, atol=2e-15)
    if not solution.success:
        raise RuntimeError(f'Referência contínua falhou: {solution.message}')
    target = solution.y[:,-1]
    rows=[]
    rates={}
    fig,ax = plt.subplots(figsize=(8.0,5.0))
    colors = {'EF':'#2166ad','EB':'#e08020'}
    for method in ('EF','EB'):
        H=[]; E=[]
        for n in Ns:
            h=T/n
            trial=_trajectory(p, method, x0, h, n_steps=n)
            if trial['X'] is None:
                raise RuntimeError(f'Precisão falhou: {method}, N={n}: {trial["falha"]}')
            err=float(np.linalg.norm(trial['X'][-1]-target))
            if err <= 0:
                raise RuntimeError(f'Erro não positivo em {method}, N={n}')
            rows.append(dict(metodo=method, kappa=100, T=T, N=n, h=h,
                             erro_final=err, solver_status=trial['status'],
                             max_implicit_residual=trial['info'].get('max_implicit_residual',0)))
            H.append(h); E.append(err)
        slope=float(np.polyfit(np.log(H),np.log(E),1)[0])
        rates[method]=slope
        ax.loglog(H,E,'o-' if method=='EF' else 's--',color=colors[method],
                  linewidth=1.9,markersize=5,label=f'{METHOD_NAMES[method]} ($p={slope:.2f}$)')
    # E_ref=Ch (origem matemática; não representável em escala log-log).
    midpoint=len(Ns)//2
    hmid=T/Ns[midpoint]
    efs=[r['erro_final'] for r in rows if r['metodo']=='EF']
    ebs=[r['erro_final'] for r in rows if r['metodo']=='EB']
    C=float(np.sqrt(efs[midpoint]*ebs[midpoint])/hmid)
    hs=np.array([T/n for n in Ns])
    ax.loglog(hs,C*hs,':',color='0.4',linewidth=1.4,label=r'Referência $O(h)$')
    ax.invert_xaxis()
    ax.set_xticks(hs,[f'{h:.3g}' for h in hs])
    def h_to_n(h):
        h=np.asarray(h,dtype=float)
        return np.divide(T,h,out=np.full_like(h,np.inf),where=h!=0)
    def n_to_h(n):
        n=np.asarray(n,dtype=float)
        return np.divide(T,n,out=np.full_like(n,np.inf),where=n!=0)
    top=ax.secondary_xaxis('top',functions=(h_to_n,n_to_h))
    top.set_xticks(list(Ns),[str(n) for n in Ns]);top.set_xlabel('Número de passos $N$')
    ax.set(xlabel=r'Passo $h$ decrescente, $T=Nh=0{,}05$',
           ylabel=r'Erro $\|x_N-x(T)\|_2$',
           title='Precisão temporal: função não quadrática, $T$ fixo')
    ax.grid(which='both',alpha=.20)
    ax.legend(fontsize=9)
    fig.tight_layout()
    png(fig,out['figures']/'auxiliares/precisao_temporal.png')
    csv_write(out['tables']/'auxiliares/precisao_temporal.csv',rows)
    json_write(out['logs']/'auxiliares/precisao_config.json',{
        'kappa':100, 'x0':x0.tolist(), 'T':T, 'Ns':list(Ns),
        'referencia':'scipy.integrate.solve_ivp DOP853',
        'rtol':2e-13,'atol':2e-15,'xT_referencia':target.tolist(),
        'ordens_estimadas':rates,
        'nota':'Esta é integração até T fixo; não é comparação de iterações até o mínimo.'})
    return rows



def experiment_trajectory_robustness(*, piloto=False, root=None):
    """Fluxo, duas condições iniciais, contração, fidelidade e equação variacional.

    Todas as comparações temporais usam os MESMOS t_k = k h. A referência
    contínua é numérica, Radau, verificada com DOP853 independente.
    """
    out = folders('exp2_robustness_sensitivity', root=root)
    problem = StronglyConvex(kappa=100.0)
    x0 = np.array([1.0, 1.0])
    delta0 = np.array([0.10, -0.10])
    x0_other = x0 + delta0
    h = 0.01
    N = 40 if piloto else 80
    T = N*h
    t = h*np.arange(N+1)
    q_ef = max(abs(1-h*problem.m), abs(1-h*problem.L))
    q_eb = 1/(1+h*problem.m)
    assert q_ef < 1 and q_eb < 1

    def integrate(initial, method='Radau'):
        kwargs = dict(fun=lambda tt, xx: -problem.gradient(xx),
                      t_span=(0, T), y0=initial, t_eval=t,
                      method=method, rtol=1e-11, atol=1e-13)
        if method == 'Radau':
            kwargs['jac'] = lambda tt, xx: -problem.hessian(xx)
        sol = solve_ivp(**kwargs)
        if not sol.success or sol.y.shape != (2, N+1):
            raise RuntimeError(f'Falhou integração de referência {method}: {sol.message}')
        return sol.y.T

    ref0 = integrate(x0)
    ref1 = integrate(x0_other)
    independent_ref = integrate(x0, method='DOP853')
    independent_disagreement = np.linalg.norm(ref0-independent_ref, axis=1)
    if independent_disagreement.max() > 1e-8:
        raise RuntimeError('Solvers de referência discordam acima de 1e-8')

    ef0, _ = forward_euler(problem.gradient, x0, h, N)
    ef1, _ = forward_euler(problem.gradient, x0_other, h, N)
    eb0, info0 = backward_euler(problem.gradient, problem.hessian, x0, h, N,
                                inner_tol=1e-12)
    eb1, info1 = backward_euler(problem.gradient, problem.hessian, x0_other, h, N,
                                inner_tol=1e-12)

    epsilon = 1e-4
    direction = np.array([1.0, -1.0])/np.sqrt(2.0)
    ref_pert = integrate(x0+epsilon*direction)

    def augmented_rhs(tt, z):
        xx = z[:2]
        xi = z[2:]
        return np.r_[-problem.gradient(xx), -problem.hessian(xx) @ xi]

    varsol = solve_ivp(augmented_rhs, (0, T), np.r_[x0, direction],
                       t_eval=t, method='Radau', rtol=1e-11, atol=1e-13)
    if not varsol.success:
        raise RuntimeError('Equação variacional: '+varsol.message)
    xi = varsol.y[2:,:].T
    derivative_fd = (ref_pert-ref0)/epsilon
    variational_mismatch = np.linalg.norm(derivative_fd-xi, axis=1)
    if variational_mismatch.max() > 2e-3:
        raise RuntimeError('Equação variacional não reproduz a derivada do fluxo')

    trajectories = {'Fluxo':(ref0, ref1), 'EF':(ef0,ef1), 'EB':(eb0,eb1)}
    bounds = {
        'Fluxo':np.linalg.norm(delta0)*np.exp(-problem.m*t),
        'EF':np.linalg.norm(delta0)*q_ef**np.arange(N+1),
        'EB':np.linalg.norm(delta0)*q_eb**np.arange(N+1),
    }
    rows=[]
    for name,(xa,xb) in trajectories.items():
        separations=np.linalg.norm(xa-xb,axis=1)
        if np.any(separations > bounds[name] + 5e-9):
            raise AssertionError(f'Limite de contração violado por {name}')
        for k in range(N+1):
            error_to_flow=(0.0 if name=='Fluxo' else float(np.linalg.norm(xa[k]-ref0[k])))
            rows.append(dict(metodo=name, k=k, t=float(t[k]), h=h, kappa=problem.kappa,
                distancia_entre_trajetorias=float(separations[k]),
                limite_teorico_contracao=float(bounds[name][k]),
                erro_ao_fluxo_mesmo_t=error_to_flow,
                discrepancia_referencias=float(independent_disagreement[k])))

    fig, axes = plt.subplots(1,3,figsize=(15.0,4.0))
    colors={'Fluxo':'#222222','EF':'#2371ad','EB':'#c87321'}
    for name,(xa,xb) in trajectories.items():
        dist=np.linalg.norm(xa-xb,axis=1)
        axes[0].semilogy(t,dist,color=colors[name],lw=1.9,label=name)
        axes[0].semilogy(t,bounds[name],color=colors[name],ls=':',lw=1.,alpha=.65)
    axes[0].set(xlabel='$t=kh$',ylabel=r'$\|x(t;a)-x(t;b)\|$',
                title='Sensibilidade a condição inicial')
    axes[0].grid(alpha=.18,which='both'); axes[0].legend(fontsize=8)
    for name,X in [('EF',ef0),('EB',eb0)]:
        err=np.linalg.norm(X-ref0,axis=1)
        axes[1].semilogy(t[1:],np.maximum(err[1:],1e-16),color=colors[name],lw=1.8,label=name)
    axes[1].set(xlabel='$t=kh$',ylabel=r'$\|x_k-x_{ref}(t_k)\|$',
                title='Fidelidade temporal (não otimalidade)')
    axes[1].grid(alpha=.18,which='both'); axes[1].legend(fontsize=8)
    axes[2].plot(t,np.linalg.norm(xi,axis=1),lw=2,color='#222222',label='Equação variacional')
    axes[2].plot(t,np.linalg.norm(derivative_fd,axis=1),ls='--',lw=1.6,
                 color='#7b4a9d',label='Diferença finita do fluxo')
    axes[2].set(xlabel='$t$',ylabel=r'$\|D\Phi_t(x_0)v\|$',
                title='Sensibilidade linearizada')
    axes[2].grid(alpha=.18); axes[2].legend(fontsize=7.8)
    fig.tight_layout()
    png(fig,out['figures']/'auxiliares/trajetorias_perturbacoes.png')
    csv_write(out['tables']/'auxiliares/trajetorias_perturbacoes.csv',rows)
    csv_write(out['tables']/'auxiliares/equacao_variacional.csv',[
        dict(t=float(t[k]), xi_1=float(xi[k,0]),xi_2=float(xi[k,1]),
             diferenca_finita_1=float(derivative_fd[k,0]),
             diferenca_finita_2=float(derivative_fd[k,1]),
             discrepancia=float(variational_mismatch[k]))
        for k in range(N+1)])
    json_write(out['logs']/'auxiliares/perturbacoes_config.json',dict(
        kappa=problem.kappa,m=problem.m,L=problem.L,
        x0=x0.tolist(),x0_perturbado=x0_other.tolist(),
        epsilon_diferenca_finita=epsilon,direcao=direction.tolist(),
        h=h,N=N,T=T,q_ef=q_ef,q_eb=q_eb,
        max_diferenca_referencias=float(independent_disagreement.max()),
        max_discrepancia_variacional=float(variational_mismatch.max()),
        max_residuo_EB=float(max(info0['max_implicit_residual'],info1['max_implicit_residual'])),
        solvers_referencia=['Radau','DOP853'],rtol=1e-11,atol=1e-13,
        nota='Fluxo de referência aproximado numericamente; erro no mesmo T não é progresso de otimização.'))
    return rows


def experiment_implicit_residual(*, piloto=False, root=None):
    """Certificação do erro do passo implícito por monotonicidade forte.

    Perturbações controladas de uma solução numérica de referência do passo,
    mais um passo realmente computado pelo Newton interno.
    """
    out = folders('exp2_robustness_sensitivity',root=root)
    p=StronglyConvex(kappa=100.)
    x0=np.array([2.0,1.0])
    h=0.5
    # A referência NÃO é declarada exata: seu erro é certificado via resíduo.
    ref, _ = backward_euler(p.gradient,p.hessian,x0,h,1,
                           inner_tol=1e-13,max_newton=25)
    yref=ref[-1]
    rref=float(np.linalg.norm(yref-x0+h*p.gradient(yref)))
    v=np.array([1.0,1.0])/np.sqrt(2.0)
    magnitudes=(1e-1,1e-2,1e-3,1e-4) if piloto else (1e-1,1e-2,1e-3,1e-4,1e-5)
    candidates=[(f'perturbacao_{delta:g}', yref+delta*v,float(delta)) for delta in magnitudes]
    actual,_=backward_euler(p.gradient,p.hessian,x0,h,1,inner_tol=1e-5,max_newton=25)
    candidates.append(('Newton_interno_tol_1e-5',actual[-1],float('nan')))
    rows=[]
    for name,y,delta in candidates:
        residual=float(np.linalg.norm(y-x0+h*p.gradient(y)))
        deviation=float(np.linalg.norm(y-yref))
        bound=residual/(1+h*p.m)
        # Limite entre duas aproximações, com ambos os resíduos considerados.
        validated_bound=(residual+rref)/(1+h*p.m)
        if deviation>validated_bound+2e-12:
            raise AssertionError('Falhou certificação de resíduo implícito')
        rows.append(dict(candidato=name,perturbacao_aplicada=delta,
                         h=h,kappa=p.kappa,m=p.m,
                         residuo_equacao_implicita=residual,
                         desvio_referencia_numerica=deviation,
                         limite_para_raiz_exata=bound,
                         residuo_referencia=rref,
                         limite_comparacao_duas_aproximacoes=validated_bound,
                         limite_respeitado=True))
    csv_write(out['tables']/'auxiliares/residuo_implicito.csv',rows)
    data=[r for r in rows if r['candidato'].startswith('perturbacao_')]
    fig,ax=plt.subplots(figsize=(7.5,4.8))
    ax.loglog([r['residuo_equacao_implicita'] for r in data],
              [r['desvio_referencia_numerica'] for r in data],
              'o-',color='#2371ad',lw=1.7,label='Distância à referência numérica')
    ax.loglog([r['residuo_equacao_implicita'] for r in data],
              [r['limite_comparacao_duas_aproximacoes'] for r in data],
              's--',color='#b36b20',lw=1.7,
              label=r'$(\|r\|+\|r_{ref}\|)/(1+hm)$')
    ax.set(xlabel=r'Resíduo implícito $\|r\|$',
           ylabel='Erro / limite certificado',
           title='Robustez do passo EB à resolução interna')
    ax.grid(alpha=.2,which='both');ax.legend(fontsize=9)
    fig.tight_layout()
    png(fig,out['figures']/'auxiliares/residuo_implicito.png')
    json_write(out['logs']/'auxiliares/residuo_implicito_config.json',dict(kappa=p.kappa,m=p.m,h=h,
        x0=x0.tolist(),referencia=yref.tolist(),residuo_referencia=rref,
        nota='Referência é solução aproximada; critério validado usa soma dos resíduos.'))
    return rows



# ===========================================================================
# INVESTIGAÇÃO 2.2: FAMÍLIA NÃO QUADRÁTICA ACOPLADA
# ===========================================================================


def _coupled_reference(problem, initial, horizon, method='Radau'):
    """Solução numérica de referência, não solução analítica.

    Mantemos a interpolação densa do integrador para avaliar todos os métodos
    nos mesmos tempos, sem interpolar linearmente os iterados EF/EB.
    """
    kwargs = dict(
        fun=lambda t, x: -problem.gradient(x),
        t_span=(0., float(horizon)), y0=np.asarray(initial, dtype=float),
        method=method, rtol=1e-11, atol=1e-13, dense_output=True,
    )
    if method == 'Radau':
        kwargs['jac'] = lambda t, x: -problem.hessian(x)
    sol = solve_ivp(**kwargs)
    if not sol.success or sol.sol is None:
        raise RuntimeError(f'Falha na referência {method}: {sol.message}')
    return sol


def _coupled_reference_check(problem, initial, horizon, times):
    """Compara dois integradores independentes para a mesma condição inicial."""
    radau = _coupled_reference(problem, initial, horizon, 'Radau')
    dop = _coupled_reference(problem, initial, horizon, 'DOP853')
    discrepancy = np.linalg.norm(radau.sol(times)-dop.sol(times), axis=0)
    maximum = float(np.max(discrepancy))
    if not np.isfinite(maximum) or maximum > 1e-8:
        raise RuntimeError(f'Referências Radau/DOP853 discordam: {maximum:.3e}')
    return radau, maximum


def _coupled_steps(problem, method, x0, h, n):
    """Executa EF/EB sem parada antecipada, preservando t_k = kh."""
    trial = _trajectory(problem, method, x0, h, n_steps=n)
    if trial['X'] is None or trial['status'] != 'Fixed Steps':
        raise RuntimeError(f'{method}: falha inesperada: {trial["falha"] or trial["status"]}')
    if len(trial['X']) != n+1:
        raise RuntimeError(f'{method}: trajetória com comprimento inesperado')
    return trial['X'], trial['info']


def _slow_angle_deg(H):
    """Orientação do autovetor de menor autovalor, com sinal fixado em v[0]>0."""
    _, eigvecs = np.linalg.eigh(H)
    v = eigvecs[:, 0]
    if v[0] < 0:
        v = -v
    return float(np.degrees(np.arctan2(v[1], v[0])))


def experiment_coupled_trajectories(*, piloto=False, root=None):
    """Varia o passo sem variar a função, x0 e o tempo final T=3.

    Dois painéis por passo: em cada painel o fluxo (Radau) e EF/EB são
    comparados geometricamente. Referência DOP853 confere Radau.
    """
    _visual_m2()
    out = folders('exp2_robustness_sensitivity', root=root)
    problem = CoupledNonQuadratic(kappa=2., epsilon=.35)
    x0 = np.array([1.2, .8])
    T = 3.0
    regimes = ((.15, 20), (.60, 5))
    dense_time = np.linspace(0., T, 501)
    ref, max_disagreement = _coupled_reference_check(problem, x0, T, dense_time)
    ref_dense = ref.sol(dense_time).T

    grid = np.linspace(-.5, 1.5, 320)
    X, Y = np.meshgrid(grid, grid)
    S = X+Y
    Z = .5*(X**2 + problem.kappa*Y**2) + problem.epsilon*(np.sin(S)-S)
    levels = np.geomspace(.008, 2.5, 13)
    rows, summary, angles = [], [], []
    fig, axes = plt.subplots(1, 2, figsize=(12.4, 7.1),
                             sharex=True, sharey=True)
    colors = {'EF': M2_COLORS['ef'], 'EB': M2_COLORS['eb']}
    all_handles = None

    for j, (ax, (h, n)) in enumerate(zip(axes, regimes)):
        if not (0 < h < 2/problem.L and np.isclose(h*n, T)):
            raise ValueError('Passos precisam respeitar a faixa estável e T fixo')
        tk = h*np.arange(n+1)
        reference_nodes = ref.sol(tk).T
        ax.contour(X, Y, Z, levels=levels, colors='.71',
                   linewidths=.70, alpha=.76, zorder=1)
        continuous, = ax.plot(ref_dense[:,0], ref_dense[:,1],
                              color=M2_COLORS['fluxo'], lw=2.05,
                              label='Fluxo contínuo (referência numérica)',
                              zorder=4)
        handles = [continuous]
        max_errors_grid = {}
        for method, marker in (('EF', 'o'), ('EB', 's')):
            traj, info = _coupled_steps(problem, method, x0, h, n)
            line, = ax.plot(traj[:,0], traj[:,1],
                            marker=marker, linestyle='-',
                            color=colors[method], lw=1.40, ms=4.2 if n <= 5 else 3.2,
                            label='Euler forward' if method=='EF' else 'Euler backward',
                            zorder=5 if method=='EF' else 6)
            handles.append(line)
            error = np.linalg.norm(traj-reference_nodes, axis=1)
            max_errors_grid[method] = float(error.max())
            for k, (x, e) in enumerate(zip(traj, error)):
                rows.append(dict(cenario=f'h={h:g}', metodo=method,
                                 h=float(h), N=n, T=T, k=k, t=float(tk[k]),
                                 x=float(x[0]), y=float(x[1]),
                                 erro_ao_fluxo=float(e)))
            summary.append(dict(cenario=f'h={h:g}', metodo=method,
                                h=h, N=n, T=T, status=info['status'],
                                erro_final=float(error[-1]),
                                maior_erro_na_malha=float(error.max()),
                                max_residuo_implicito=float(info['max_implicit_residual'])))
        ini, = ax.plot(*x0, '*', color='black', ms=10, zorder=8,
                       label='Condição inicial')
        minimum, = ax.plot(0,0,'x',color='black', ms=8, mew=1.8,
                           label='Minimizador', zorder=8)
        handles.extend((ini, minimum))
        if j == 0:
            all_handles = handles
        ax.set_title(rf'({chr(97+j)}) Passo $h={h:g}$, $N={n}$',
                     pad=10, fontsize=11.4)
        # O erro máximo na malha distingue os percursos mesmo quando
        # os erros finais são quase iguais (especialmente para h=0,6).
        ax.text(.04, .96,
                'Maior erro na malha $t_k$:'
                '\n' + rf'EF {max_errors_grid["EF"]:.3f}  |  EB {max_errors_grid["EB"]:.3f}',
                ha='left', va='top', transform=ax.transAxes,
                color='.30', fontsize=8.7, linespacing=1.4)
        ax.set(xlim=(-.20, 1.40), ylim=(-.21, 1.22))
        ax.set_aspect('equal', adjustable='box')
        _axis_m2(ax)

    for i, (tt, x) in enumerate(zip(dense_time, ref_dense)):
        angle = _slow_angle_deg(problem.hessian(x))
        angles.append(dict(t=float(tt), x=float(x[0]), y=float(x[1]),
                           hess_misto=float(problem.hessian(x)[0,1]),
                           angulo_modo_lento_graus=angle))

    fig.suptitle('Geometria das trajetórias na função acoplada',
                 fontsize=14.6, y=.979)
    fig.text(.5, .926, rf'$\kappa={problem.kappa:g}$, '
             rf'$\varepsilon={problem.epsilon:g}$, '
             r'$x_0=(1{,}2;\,0{,}8)$, '
             rf'$T={T:g}$; ambos os passos satisfazem $h<2/L$',
             ha='center', va='center', fontsize=10, color='.34')
    fig.supxlabel(r'Coordenada $x_1$', fontsize=11, y=.139)
    fig.supylabel(r'Coordenada $x_2$', fontsize=11, x=.026)
    fig.legend(all_handles, [h.get_label() for h in all_handles],
               ncol=3, loc='lower center', bbox_to_anchor=(.5,.015),
               frameon=False, fontsize=9.1, handlelength=2.6,
               columnspacing=1.6)
    fig.subplots_adjust(left=.092, right=.983, top=.824,
                        bottom=.218, wspace=.20)
    png(fig, out['figures']/'02_acoplada_trajetorias.png')

    csv_write(out['tables']/'02_acoplada_trajetorias.csv',rows)
    csv_write(out['tables']/'02_acoplada_resumo.csv',summary)
    csv_write(out['tables']/'02_acoplada_hessiana_ao_longo_fluxo.csv',angles)
    json_write(out['logs']/'02_acoplada_trajetorias_config.json',dict(
        problema='CoupledNonQuadratic',kappa=problem.kappa,
        epsilon=problem.epsilon,m=problem.m,L=problem.L,
        x0=x0.tolist(),T=T,regimes=[{'h':h,'N':n} for h,n in regimes],
        solvers_referencia=['Radau','DOP853'],rtol=1e-11,atol=1e-13,
        max_discrepancia_referencias=max_disagreement,
        angulo_inicial_graus=angles[0]['angulo_modo_lento_graus'],
        angulo_final_graus=angles[-1]['angulo_modo_lento_graus'],
        nota='Erros finais e máximos na malha t_k, com mesmo T nos dois passos. '
             'A anotação mostra o máximo na malha, não o erro final. '
             'Referência contínua é numérica, não exata; '
             'direções da Hessiana variam com o estado.'))
    return summary


def _coupled_sharp_bounds(problem):
    """Limites espectrais globais refinados para H(x) da função acoplada.

    H(x) = A - eps sin(x1+x2) vv^T,
    A = diag(1,kappa), v=(1,1). Em ordem de Loewner:
       A - eps vv^T <= H(x) <= A + eps vv^T.
    Assim m_* = lambda_min(A - eps vv^T),
          L_* = lambda_max(A + eps vv^T).
    Para eps em (0,1/2), m_*>0. Não mudar os limites conservadores
    definidos na classe do problema, que seguem válidos e são usados
    para a seleção original dos passos.
    """
    A = np.diag((1., float(problem.kappa)))
    vv = np.ones((2, 2), dtype=float)
    m_star = float(np.linalg.eigvalsh(A-float(problem.epsilon)*vv)[0])
    L_star = float(np.linalg.eigvalsh(A+float(problem.epsilon)*vv)[-1])
    if not (0 < m_star <= L_star and m_star >= problem.m-1e-12
            and L_star <= problem.L+1e-12):
        raise AssertionError('Limites espectrais globais refinados inválidos')
    return m_star, L_star


def experiment_coupled_sensitivity(*, piloto=False, root=None):
    """Duas condições iniciais + derivada cruzada do fluxo.

    A quantidade D Phi_t(x0)[e1]_2 detecta efeito de x0,1 sobre x2(t).
    Para o problema separável essa derivada cruzada é identicamente zero.
    """
    _visual_m2()
    out = folders('exp2_robustness_sensitivity', root=root)
    problem = CoupledNonQuadratic(kappa=2., epsilon=.35)
    a=np.array([1.2,.8])
    delta=np.array([.08,-.06])
    b=a+delta
    e1=np.array([1.,0.])
    eps_fd=1e-5
    h=.30
    n=10
    T=n*h
    t=h*np.arange(n+1)
    t_dense=np.linspace(0,T,301)

    sol_a, difference_a = _coupled_reference_check(problem,a,T,t_dense)
    sol_b, difference_b = _coupled_reference_check(problem,b,T,t_dense)
    sol_fd = _coupled_reference(problem,a+eps_fd*e1,T)
    ref_a=sol_a.sol(t).T
    ref_b=sol_b.sol(t).T
    refs={'Fluxo':(ref_a,ref_b)}
    residuals=[]
    for method in ('EF','EB'):
        Xa, info_a=_coupled_steps(problem,method,a,h,n)
        Xb, info_b=_coupled_steps(problem,method,b,h,n)
        refs[method]=(Xa,Xb)
        residuals.append(float(max(info_a['max_implicit_residual'],
                                   info_b['max_implicit_residual'])))

    def variational_rhs(tt,z):
        x=z[:2]
        xi=z[2:]
        return np.r_[-problem.gradient(x),-problem.hessian(x)@xi]

    variational=solve_ivp(variational_rhs,(0.,T),np.r_[a,e1],
                          method='Radau',dense_output=True,
                          rtol=1e-11,atol=1e-13)
    if not variational.success or variational.sol is None:
        raise RuntimeError('Falha da equação variacional: '+variational.message)
    xi=variational.sol(t_dense)[2:,:].T
    fd=(sol_fd.sol(t_dense).T-sol_a.sol(t_dense).T)/eps_fd
    discrepancy=np.linalg.norm(xi-fd,axis=1)
    if np.max(discrepancy)>2e-4:
        raise RuntimeError('Sensibilidade por equação variacional não confere com diferença finita')

    k=np.arange(n+1)
    # Constantes globais refinadas: rigorosamente válidas para qualquer x.
    # A contração do fluxo usa m_*, enquanto as discretizações utilizam
    # as mesmas hipóteses refinadas em seus fatores q_EF e q_EB.
    m_star, L_star = _coupled_sharp_bounds(problem)
    qef=max(abs(1-h*m_star),abs(1-h*L_star))
    qeb=1/(1+h*m_star)
    if not (qef < 1 and qeb < 1):
        raise AssertionError('Passo não contrativo sob limites refinados')
    bounds={'Fluxo':np.linalg.norm(delta)*np.exp(-m_star*t),
            'EF':np.linalg.norm(delta)*qef**k,
            'EB':np.linalg.norm(delta)*qeb**k}
    colors={'Fluxo':'#222222','EF':'#2166ad','EB':'#d27a1d'}
    rows=[]
    for method,(Xa,Xb) in refs.items():
        d=np.linalg.norm(Xa-Xb,axis=1)
        if np.any(d>bounds[method]+5e-9):
            raise AssertionError(f'Limite global de contração não confirmado: {method}')
        for j in range(n+1):
            rows.append(dict(metodo=method,k=int(j),t=float(t[j]),h=h,
                             distancia_entre_trajetorias=float(d[j]),
                             limite_teorico=float(bounds[method][j]),
                             erro_ao_fluxo_a=(0. if method=='Fluxo' else
                                float(np.linalg.norm(Xa[j]-ref_a[j])))))
    crossing=[dict(t=float(tt), derivada_cruzada_variacional=float(x[1]),
                   derivada_cruzada_diferenca_finita=float(y[1]),
                   discrepancia=float(e))
              for tt,x,y,e in zip(t_dense,xi,fd,discrepancy)]

    # Desenha o fluxo contínuo em malha densa, ao contrário das sequências
    # discretas, que são representadas somente nos instantes t_k.
    ref_a_dense = sol_a.sol(t_dense).T
    ref_b_dense = sol_b.sol(t_dense).T
    d_dense = np.linalg.norm(ref_a_dense-ref_b_dense, axis=1)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.4, 6.45))
    line_flow, = ax1.semilogy(t_dense, _discrete_visible(d_dense),
                             color=M2_COLORS['fluxo'], lw=2.05,
                             label='Fluxo contínuo (referência)')
    left_handles = [line_flow]
    for method in ('EF', 'EB'):
        Xa, Xb = refs[method]
        line, = ax1.semilogy(t, _discrete_visible(np.linalg.norm(Xa-Xb,axis=1)),
                             marker='o' if method=='EF' else 's',
                             markersize=4, lw=1.55,
                             color=colors[method], label=method)
        left_handles.append(line)
    bound_line, = ax1.semilogy(t_dense, np.linalg.norm(delta)*np.exp(-m_star*t_dense),
                              ls=(0, (2, 2)), color='.42', lw=1.5,
                              label=r'Limite contínuo $e^{-m_*t}\|a-b\|$')
    left_handles.append(bound_line)
    for method in ('EF','EB'):
        extra_bound, = ax1.semilogy(t,bounds[method],ls='--',
            color=colors[method],lw=1.25,alpha=.75,
            label=f'Cota {method}')
        left_handles.append(extra_bound)
    ax1.set(xlabel=r'Tempo $t=kh$ (EF/EB)',
            ylabel=r'Distância entre soluções $\|x^a-x^b\|_2$',
            title='(a) Contração entre trajetórias')
    ax1.text(.98, .95, rf'Limite: $m_*={m_star:.4f}$',
             transform=ax1.transAxes, ha='right', va='top',
             fontsize=9, color='.36')
    _axis_m2(ax1, logy=True)

    variational_line, = ax2.plot(t_dense, xi[:,1],
                                color=M2_COLORS['variacional'], lw=2.1,
                                label=r'Equação variacional $S_{21}(t)$')
    # A diferença finita valida a curva, mas é visualmente indistinguível
    # dela nesta escala. Mantemos os dados e o erro no CSV e no JSON.
    zero_line = ax2.axhline(0., color='.46', lw=1.2,
                           ls=(0, (2, 2)),
                           label='Caso separável: $S_{21}=0$')
    peak_idx = int(np.argmax(xi[:,1]))
    t_peak, s_peak = float(t_dense[peak_idx]), float(xi[peak_idx,1])
    ax2.annotate(rf'Máximo $\approx {s_peak:.3f}$',
                 xy=(t_peak, s_peak), xytext=(t_peak+.48, s_peak*.88),
                 fontsize=8.8, color='.34',
                 arrowprops={'arrowstyle':'-', 'lw':.85, 'color':'.43'})
    ax2.set(xlabel='Tempo $t$', ylabel=r'Sensibilidade cruzada $S_{21}(t)$',
            title='(b) Influência da coordenada inicial $x_{0,1}$')
    ax2.set_ylim(bottom=-.008, top=max(.12, 1.17*s_peak))
    _axis_m2(ax2)
    # Duas legendas abaixo dos respectivos painéis; não obstruem dados.
    ax1.legend(handles=left_handles, loc='upper center',
               bbox_to_anchor=(.5, -.19), ncol=2, fontsize=8.8,
               columnspacing=1.2, handlelength=2.5)
    ax2.legend(handles=[variational_line, zero_line],
               loc='upper center', bbox_to_anchor=(.5, -.19),
               ncol=2, fontsize=8.7, columnspacing=1.2,
               handlelength=2.5)
    fig.suptitle('Contração e sensibilidade na função acoplada',
                 fontsize=14.5, y=.975)
    fig.text(.5, .925,
             rf'$\kappa={problem.kappa:g}$, '
             rf'$\varepsilon={problem.epsilon:g}$; '
             rf'$h={h:g}$, $T={T:g}$; perturbação inicial $\|a-b\|={np.linalg.norm(delta):g}$',
             ha='center', va='center', fontsize=10, color='.36')
    fig.subplots_adjust(left=.092, right=.984, bottom=.260,
                        top=.820, wspace=.25)
    png(fig, out['figures']/'03_acoplada_sensibilidade.png')
    csv_write(out['tables']/'03_acoplada_contracao.csv',rows)
    csv_write(out['tables']/'03_acoplada_derivada_cruzada.csv',crossing)
    json_write(out['logs']/'03_acoplada_sensibilidade_config.json',dict(
        problema='CoupledNonQuadratic',kappa=problem.kappa,
        epsilon=problem.epsilon,m=problem.m,L=problem.L,
        m_refinado=m_star,L_refinado=L_star,
        a=a.tolist(),b=b.tolist(),h=h,N=n,T=T,
        direcao_diferenca_finita=e1.tolist(),eps_fd=eps_fd,
        qef=qef,qeb=qeb,max_erro_variacional=float(np.max(discrepancy)),
        max_sensibilidade_cruzada=float(np.max(np.abs(xi[:,1]))),
        max_discrepancia_referencias=float(max(difference_a,difference_b)),
        max_residuo_EB=float(max(residuals)),
        solvers_referencia=['Radau','DOP853'],rtol=1e-11,atol=1e-13,
        nota='Sensibilidade cruzada e contração são propriedades distintas. '
             'Limite contínuo e fatores discretos usam m_*, L_* globais; '
             'os dados numéricos das trajetórias não são alterados. '
             'Curva contínua é referência numérica de alta precisão.'))
    return rows


# ===========================================================================
# INVESTIGAÇÃO 2.3: ROBUSTEZ ÀS PERTURBAÇÕES E SENSIBILIDADE DISCRETA
# ===========================================================================

from src.analysis.perturbation_bounds import (
    contraction_factors, discrete_forcing_bounds,
    continuous_exponential_bound, difference_of_functions_bound,
)
from src.analysis.sensitivity import discrete_sensitivity
from src.problems.linear_perturbation import LinearTilt


def _reference_forced(problem, initial, horizon, forcing, method='Radau'):
    """Fluxo forçado integrado com referência de alta precisão."""
    kwargs=dict(fun=lambda tt, x: -problem.gradient(x)+forcing(tt),
                t_span=(0.,float(horizon)), y0=np.asarray(initial,dtype=float),
                method=method,rtol=1e-11,atol=1e-13,dense_output=True)
    if method=='Radau':
        kwargs['jac']=lambda tt,x:-problem.hessian(x)
    sol=solve_ivp(**kwargs)
    if not sol.success or sol.sol is None:
        raise RuntimeError('Referência forçada: '+sol.message)
    return sol


def _run_forced_coupled(problem, *, initial, h, n, amplitude, beta):
    """Dados completos das distâncias e cotas, para um perfil de u(t)."""
    t=h*np.arange(n+1)
    T=n*h
    direction=np.array([1.,0.])
    forcing=lambda tt: amplitude*np.exp(-beta*tt)*direction
    zero=lambda tt: np.zeros(2)
    ref_base, dis_base=_coupled_reference_check(problem,initial,T,t)
    sol_forced=_reference_forced(problem,initial,T,forcing,'Radau')
    sol_check=_reference_forced(problem,initial,T,forcing,'DOP853')
    ref_dis=float(np.max(np.linalg.norm(sol_forced.sol(t)-sol_check.sol(t),axis=0)))
    if ref_dis>1e-8:
        raise RuntimeError('Duas referências do fluxo forçado discordam')
    runs={'Fluxo':(ref_base.sol(t).T,sol_forced.sol(t).T)}
    residuals={}
    for name in ('EF','EB'):
        if name=='EF':
            unpert,iu=forward_euler(problem.gradient,initial,h,n)
            pert,ip=forward_euler(problem.gradient,initial,h,n,forcing=forcing)
        else:
            unpert,iu=backward_euler(problem.gradient,problem.hessian,initial,h,n,
                                     inner_tol=1e-13,max_newton=25)
            pert,ip=backward_euler(problem.gradient,problem.hessian,initial,h,n,
                                   inner_tol=1e-13,max_newton=25,forcing=forcing)
        runs[name]=(unpert,pert)
        residuals[name]=max(iu['max_implicit_residual'],ip['max_implicit_residual'])
    m,L=problem.sharp_bounds()
    envelope={}
    norm_samples=amplitude*np.exp(-beta*t)
    envelope['Fluxo']=continuous_exponential_bound(t,0.,m,amplitude,beta)
    envelope['EF'],envelope['EB']=discrete_forcing_bounds(
        0.,h,m,L,norm_samples,norm_samples)
    rows=[]
    curves={}
    for name,(base,pert) in runs.items():
        d=np.linalg.norm(pert-base,axis=1)
        c=envelope[name]
        if np.any(d>c+2e-8):
            raise AssertionError('Cota de robustez falhou: '+name)
        curves[name]=(d,c)
        for k in range(n+1):
            rows.append(dict(tipo='constante' if beta==0 else 'decrescente',
                metodo=name,k=k,t=float(t[k]),h=h,
                perturbacao_norma=float(norm_samples[k]),
                distancia=float(d[k]),cota=float(c[k]),
                fracao_da_cota=float(d[k]/c[k]) if c[k]>1e-14 else '',
                max_residuo_EB=float(residuals.get(name,0.))))
    return t,curves,rows,dict(
        beta=beta,amplitude=amplitude,h=h,n=n,m_refinado=m,L_refinado=L,
        discrepancia_referencia_normal=dis_base,
        discrepancia_referencia_forcada=ref_dis,
        maior_residuo_EB=residuals.get('EB',0.))


def experiment_coupled_forcing(*, piloto=False, root=None):
    """Confronta robustez contínua, EF e EB para u constante e decrescente."""
    _visual_m2()
    out=folders('exp2_robustness_sensitivity',root=root)
    prob=CoupledNonQuadratic(2.,.35)
    a=np.array([1.2,.8])
    h=.3
    n=20 if piloto else 30
    amplitude=.16
    beta_cases=(0., .65)
    all_rows=[]; configs=[]
    fig,axes=plt.subplots(2,2,figsize=(13.4,8.6),sharex='col')
    for c,beta in enumerate(beta_cases):
        t,curves,rows,cfg=_run_forced_coupled(prob,initial=a,h=h,n=n,
                                        amplitude=amplitude,beta=beta)
        all_rows.extend(rows);configs.append(cfg)
        ax=axes[0,c]
        for name in ('Fluxo','EF','EB'):
            obs,bnd=curves[name]
            color={'Fluxo':M2_COLORS['fluxo'], 'EF':M2_COLORS['ef'],
                   'EB':M2_COLORS['eb']}[name]
            ax.plot(t,obs,color=color,lw=2.05 if name=='Fluxo' else 1.7,
                    marker=None if name=='Fluxo' else ('o' if name=='EF' else 's'),
                    ms=3.2,markevery=max(1,n//12),label=f'{name}: distância')
            ax.plot(t,bnd,color=color,lw=1.25,ls='--',alpha=.75,
                    label=f'{name}: cota')
        ax.set_title('(a) Forçamento constante' if c==0 else '(b) Forçamento decrescente',
                     fontsize=12.0,pad=12)
        _axis_m2(ax)
        ax.set_ylim(bottom=0)
        ratio_ax=axes[1,c]
        for name in ('Fluxo','EF','EB'):
            obs,bnd=curves[name]
            ratios=np.divide(obs,bnd,out=np.full_like(obs,np.nan),where=bnd>1e-12)
            ratio_ax.plot(t,ratios,lw=1.9,ms=3.5,markevery=max(1,n//10),
                          color={'Fluxo':M2_COLORS['fluxo'],'EF':M2_COLORS['ef'],
                                 'EB':M2_COLORS['eb']}[name],label=name)
        ratio_ax.axhline(1,color='.33',lw=1.2,ls=':',label='Limite da cota')
        ratio_ax.set_ylim(0,1.08)
        ratio_ax.set_xlabel(r'Tempo $t_k=kh$')
        _axis_m2(ratio_ax)
    axes[0,0].set_ylabel(r'Distância $\|x^{u}-x^0\|_2$')
    axes[1,0].set_ylabel('Distância / cota teórica')
    handles,labels=axes[0,0].get_legend_handles_labels()
    fig.legend(handles,labels,loc='lower center',ncol=3,
               bbox_to_anchor=(.5,.02),fontsize=9.3,handlelength=2.7)
    fig.suptitle('Robustez a forçamentos aditivos: fluxo, EF e EB',fontsize=15,y=.99)
    fig.text(.5,.951,rf'$\kappa=2$, $\varepsilon=0{{,}}35$, $h={h:g}$, '
             rf'$\|u(0)\|={amplitude:g}$; '
             r'linhas cheias: distância observada; tracejadas: cota',
             ha='center',fontsize=10,color='.34')
    fig.subplots_adjust(top=.88,bottom=.14,left=.09,right=.98,hspace=.22,wspace=.21)
    png(fig,out['figures']/'04_acoplada_forcamento.png')
    csv_write(out['tables']/'04_forcamento_distancias.csv',all_rows)
    json_write(out['logs']/'04_forcamento_config.json',dict(
        problema='CoupledNonQuadratic',a=a.tolist(),
        solver_referencia=['Radau','DOP853'],
        comparacao='As cotas contínua e discretas usam m*, L*; mesmos t_k.',
        cenarios=configs))
    return all_rows


def _function_variant(prob,alt,*,a,h,n,delta,m,L,case):
    """Diferença entre objetivos: gradientes limitados por delta."""
    t=h*np.arange(n+1);T=n*h
    refa=_coupled_reference(prob,a,T,'Radau')
    refb=_coupled_reference(alt,a,T,'Radau')
    # A diferença é estimada em dois fluxos numericamente independentes.
    others=[_coupled_reference(prob,a,T,'DOP853'),
            _coupled_reference(alt,a,T,'DOP853')]
    mismatch=max(float(np.max(np.linalg.norm(ref.sol(t)-other.sol(t),axis=0)))
                 for ref,other in zip((refa,refb),others))
    if mismatch>1e-8:
        raise RuntimeError('Referências das funções diferentes discordam')
    runs={'Fluxo':(refa.sol(t).T,refb.sol(t).T)}
    for method in ('EF','EB'):
        if method=='EF':
            Xa,_=forward_euler(prob.gradient,a,h,n)
            Xb,_=forward_euler(alt.gradient,a,h,n)
        else:
            Xa,_=backward_euler(prob.gradient,prob.hessian,a,h,n,
                                inner_tol=1e-13,max_newton=25)
            Xb,_=backward_euler(alt.gradient,alt.hessian,a,h,n,
                                inner_tol=1e-13,max_newton=25)
        runs[method]=(Xa,Xb)
    bsEF,bsEB=difference_of_functions_bound(m,L,h,n,delta)
    bound={'Fluxo':continuous_exponential_bound(t,0,m,delta),
           'EF':bsEF,'EB':bsEB}
    rows=[]; curves={}
    for name,(Xa,Xb) in runs.items():
        dist=np.linalg.norm(Xa-Xb,axis=1)
        if np.any(dist>bound[name]+2e-8):
            raise AssertionError('Cota de diferença das funções: '+case+' '+name)
        curves[name]=(dist,bound[name])
        for k in range(n+1):
            rows.append(dict(caso=case,metodo=name,k=k,t=float(t[k]),
                             h=h,delta_gradientes=delta,m=m,L=L,
                             distancia=float(dist[k]),cota=float(bound[name][k])))
    return t,curves,rows,mismatch


def experiment_coupled_function_change(*, piloto=False, root=None):
    """Epsilon diferente (mesmo mínimo) versus inclinação linear (mínimos distintos)."""
    _visual_m2()
    out=folders('exp2_robustness_sensitivity',root=root)
    a=np.array([1.2,.8]);h=.3;n=20 if piloto else 35
    p=CoupledNonQuadratic(2.,.35)
    alt=CoupledNonQuadratic(2.,.20)
    m1,L1=p.sharp_bounds();m2,L2=alt.sharp_bounds()
    delta1=p.gradient_gap_bound(alt)
    t,curve1,rows1,ref1=_function_variant(p,alt,a=a,h=h,n=n,
                            delta=delta1,m=min(m1,m2),L=max(L1,L2),
                            case='variacao_epsilon')
    from src.problems.strongly_convex import StronglyConvex
    quadr=StronglyConvex(2.,0.)
    delta2=.14
    tilt=LinearTilt(quadr,np.array([delta2,0.]))
    _,curve2,rows2,ref2=_function_variant(quadr,tilt,a=a,h=h,n=n,
                            delta=delta2,m=1.,L=2.,case='inclinacao_linear')
    fig,axes=plt.subplots(1,2,figsize=(13.3,5.9))
    for ax,curves,title in zip(axes,(curve1,curve2),(
            r'(a) Variação de $\varepsilon$: mesmo mínimo',
            '(b) Perturbação linear: mínimos distintos')):
        for name in ('Fluxo','EF','EB'):
            obs,bnd=curves[name]
            color={'Fluxo':M2_COLORS['fluxo'],'EF':M2_COLORS['ef'],
                   'EB':M2_COLORS['eb']}[name]
            ax.plot(t,obs,color=color,lw=2.15,marker=None if name=='Fluxo' else 'o',
                    ms=3.0,markevery=max(1,n//10),label=name+' observado')
            ax.plot(t,bnd,color=color,lw=1.35,ls='--',alpha=.70,
                    label=name+' limite')
        ax.set_title(title,pad=10,fontsize=11.5)
        ax.set_xlabel(r'Tempo $t_k=kh$')
        ax.set_ylim(bottom=0)
        _axis_m2(ax)
    axes[0].set_ylabel(r'Distância entre soluções $\|x-\widetilde x\|_2$')
    handles,labels=axes[0].get_legend_handles_labels()
    fig.legend(handles,labels,loc='lower center',bbox_to_anchor=(.5,.012),
               ncol=3,fontsize=9,handlelength=2.5)
    fig.suptitle('Mudança da função objetivo: distância observada e limites',fontsize=14.5,y=.982)
    fig.text(.5,.927,rf'Mesmo início $a=(1{{,}}2;\,0{{,}}8)$, $h={h:g}$; '
             r'gradientes perturbados por uma cota global $\delta$',
             color='.34',ha='center',fontsize=10)
    fig.subplots_adjust(left=.085,right=.98,top=.83,bottom=.19,wspace=.23)
    png(fig,out['figures']/'05_variacao_funcao.png')
    csv_write(out['tables']/'05_variacao_funcao.csv',rows1+rows2)
    json_write(out['logs']/'05_variacao_funcao_config.json',dict(
        primeiro_caso=dict(epsilon1=p.epsilon,epsilon2=alt.epsilon,
                           delta=delta1,m=min(m1,m2),L=max(L1,L2)),
        segundo_caso=dict(delta=delta2,m=1.,L=2.,
                          minimizadores=[0.,0.],minimizador_perturbado=[delta2,0.]),
        discrepancias_referencias=[ref1,ref2],h=h,N=n,a=a.tolist()))
    return rows1+rows2


def _reference_variational_coupled(problem,a,T):
    """Integra simultaneamente fluxo e matriz S=D_a Phi_t com S(0)=I."""
    def rhs(tt,z):
        x=z[:2];S=z[2:].reshape(2,2)
        return np.r_[-problem.gradient(x),(-problem.hessian(x)@S).ravel()]
    sol=solve_ivp(rhs,(0.,T),np.r_[a,np.eye(2).ravel()],
                  method='Radau',rtol=1e-11,atol=1e-13,dense_output=True)
    if not sol.success or sol.sol is None:
        raise RuntimeError('Equação variacional contínua: '+sol.message)
    return sol


def experiment_coupled_discrete_sensitivity(*, piloto=False, root=None):
    """Sensibilidade cruzada, diferenças finitas e convergência temporal O(h)."""
    _visual_m2()
    out=folders('exp2_robustness_sensitivity',root=root)
    problem=CoupledNonQuadratic(2.,.35)
    a=np.array([1.2,.8]);d=np.array([1.,0.]);eps_fd=1e-5
    T=3.
    steps=(.3,.15,.075) if piloto else (.3,.15,.075,.0375)
    reference=_reference_variational_coupled(problem,a,T)
    tref=np.linspace(0,T,401)
    Sref=reference.sol(tref)[2:,:].T.reshape(-1,2,2)
    xref=reference.sol(tref)[:2,:].T
    regular_ref=_coupled_reference(problem,a,T,'DOP853')
    ref_dis=float(np.max(np.linalg.norm(xref-regular_ref.sol(tref).T,axis=1)))
    if ref_dis>1e-8:raise RuntimeError('Equação variacional e fluxo não concordam')
    records=[];orders=[];series={}
    for h in steps:
        n=round(T/h)
        t=h*np.arange(n+1)
        Sr=reference.sol(t)[2:,:].T.reshape(-1,2,2)
        for method in ('EF','EB'):
            if method=='EF':
                Xa,_=forward_euler(problem.gradient,a,h,n)
                Xb,_=forward_euler(problem.gradient,a+eps_fd*d,h,n)
            else:
                Xa,_=backward_euler(problem.gradient,problem.hessian,a,h,n,
                                    inner_tol=1e-13,max_newton=25)
                Xb,_=backward_euler(problem.gradient,problem.hessian,a+eps_fd*d,h,n,
                                    inner_tol=1e-13,max_newton=25)
            S=discrete_sensitivity(problem.hessian,Xa,h,method)
            xi=S@d
            fd=(Xb-Xa)/eps_fd
            fd_err=np.linalg.norm(xi-fd,axis=1)
            if np.max(fd_err)>2e-4:
                raise AssertionError('Sensibilidade discreta não concorda com diferença finita')
            error=np.linalg.norm(xi-Sr@d,axis=1)
            if np.any(~np.isfinite(error)):
                raise AssertionError('Erro não finito')
            for k in range(n+1):
                records.append(dict(metodo=method,h=h,k=k,t=float(t[k]),
                    sensibilidade_cruzada=float(xi[k,1]),
                    diferenca_finita_cruzada=float(fd[k,1]),
                    referencia_cruzada=float((Sr[k]@d)[1]),
                    erro_para_referencia=float(error[k]),
                    erro_diferenca_finita=float(fd_err[k])))
            orders.append(dict(metodo=method,h=h,erro_final=float(error[-1]),
                               max_erro_diferenca_finita=float(fd_err.max())))
            if h==steps[0]:series[method]=(t,xi)
    fig,(ax0,ax1)=plt.subplots(1,2,figsize=(13.1,5.9))
    ax0.plot(tref,Sref[:,1,0],color=M2_COLORS['fluxo'],lw=2.25,
             label='Fluxo: equação variacional')
    for method,marker in (('EF','o'),('EB','s')):
        t,xi=series[method]
        ax0.plot(t,xi[:,1],marker=marker,markersize=5,lw=1.45,
                 color=M2_COLORS[method.lower()],label=f'{method}: sensibilidade discreta')
    ax0.axhline(0,color='.66',ls=':',lw=1)
    ax0.set(xlabel=r'Tempo $t_k=kh$',ylabel=r'Sensibilidade cruzada $S_{21}(t)$',
            title='(a) Sensibilidade contínua e discreta')
    _axis_m2(ax0)
    ax0.legend(loc='best',fontsize=9)
    for name,marker in (('EF','o'),('EB','s')):
        hvals=np.array([r['h'] for r in orders if r['metodo']==name])
        errors=np.array([r['erro_final'] for r in orders if r['metodo']==name])
        ax1.loglog(hvals,errors,marker+'-',ms=6,lw=1.9,
                   color=M2_COLORS[name.lower()],label=name)
    hvals=np.array(steps)
    referr=next(x['erro_final'] for x in orders if x['metodo']=='EF' and x['h']==steps[-1])
    ax1.loglog(hvals,referr*hvals/steps[-1],':',lw=1.55,color='.48',
               label=r'Referência de inclinação $O(h)$')
    ax1.set(xlabel=r'Passo $h$',ylabel=r'$\|S_Nd-S(T)d\|_2$',
            title='(b) Erro da sensibilidade no instante $T$')
    _axis_m2(ax1,logy=True)
    ax1.legend(fontsize=9)
    fig.suptitle('Sensibilidade do fluxo e das atualizações EF/EB',fontsize=14.5,y=.983)
    fig.text(.5,.928,rf'$\kappa=2$, $\varepsilon=0{{,}}35$, $T={T:g}$; '
             r'$d=e_1$; diferenças finitas verificadas nos dados',
             ha='center',fontsize=10,color='.34')
    fig.subplots_adjust(left=.089,right=.978,top=.83,bottom=.16,wspace=.24)
    png(fig,out['figures']/'06_sensibilidade_discreta.png')
    csv_write(out['tables']/'06_sensibilidade_discreta.csv',records)
    csv_write(out['tables']/'06_ordem_sensibilidade.csv',orders)
    json_write(out['logs']/'06_sensibilidade_discreta_config.json',dict(
        problema='CoupledNonQuadratic',a=a.tolist(),direcao=d.tolist(),
        eps_fd=eps_fd,T=T,passos=list(steps),
        discrepancia_referencia=ref_dis,
        max_erro_diferenca_finita=max(x['max_erro_diferenca_finita'] for x in orders)))
    return orders



def main(analise='principais', piloto=False):
    """Quatro análises principais; demais ensaios antigos são opcionais."""
    essential=('acoplada_sensibilidade','forcamento',
               'variacao_funcao','sensibilidade_discreta')
    optional=('dissipacao','acoplada_trajetorias',
              'convergencia','robustez','precisao','trajetorias','residuo')
    selected = (essential if analise=='principais' else
                ('acoplada_trajetorias','acoplada_sensibilidade',
                 'forcamento','variacao_funcao','sensibilidade_discreta') if analise=='acoplada' else
                ('dissipacao',) if analise=='separavel' else
                ('trajetorias','residuo') if analise=='aprofundamento' else
                essential+optional if analise=='todos' else (analise,))
    runs={
        'convergencia':lambda:experiment_convergence(
            kappas=(10,) if piloto else (10,100),
            max_steps=4500 if piloto else 12000,
            mostrar_limite_auxiliar=(analise in ('convergencia','todos'))),
        'dissipacao':lambda:experiment_dissipation(piloto=piloto),
        'acoplada_trajetorias':lambda:experiment_coupled_trajectories(piloto=piloto),
        'acoplada_sensibilidade':lambda:experiment_coupled_sensitivity(piloto=piloto),
        'forcamento':lambda:experiment_coupled_forcing(piloto=piloto),
        'variacao_funcao':lambda:experiment_coupled_function_change(piloto=piloto),
        'sensibilidade_discreta':lambda:experiment_coupled_discrete_sensitivity(piloto=piloto),
        'robustez':lambda:experiment_robustness(piloto=piloto),
        'precisao':lambda:experiment_accuracy(piloto=piloto),
        'trajetorias':lambda:experiment_trajectory_robustness(piloto=piloto),
        'residuo':lambda:experiment_implicit_residual(piloto=piloto),
    }
    for name in selected:
        result = runs[name]()
        print(f'Módulo 2 — {name}: {len(result)} registros')


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--analise', choices=(
        'principais','todos','separavel','acoplada',
        'convergencia','dissipacao','acoplada_trajetorias',
        'acoplada_sensibilidade','forcamento','variacao_funcao',
        'sensibilidade_discreta','robustez','precisao',
        'aprofundamento','trajetorias','residuo'),default='principais')
    parser.add_argument('--piloto', action='store_true',
                        help='reduz apenas os ensaios extensos da função separável')
    args=parser.parse_args()
    main(args.analise,args.piloto)
