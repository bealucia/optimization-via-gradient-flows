"""Experimento 4 — fluxo gradiente versus fluxo de Newton numa sela.

As referências contínuas são ANALÍTICAS. Compara os métodos em t_k=k h,
distinguindo aproximação a ponto crítico de minimização. A função é
ilimitada inferiormente; a origem NÃO é mínimo.
"""
import argparse
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from src.problems import saddle
from src.methods.euler import forward_euler
from src.methods.newton import newton_damped
from src.output import folders, csv_write, json_write, png


def _assert_close(observed, expected, label, *, atol=2e-11):
    if not np.allclose(observed, expected, rtol=1e-11, atol=atol):
        raise AssertionError(f'Identidade teórica falhou: {label}')


def experiment_saddle(*, root=None, piloto=False):
    out = folders('exp4_newton_saddle', root=root)
    x0 = np.array([0.5, 1.0])  # f(x0)<0: Newton eleva f até zero.
    T, h = (2.0, 0.1) if piloto else (3.0, 0.1)
    N = int(round(T/h)); t = h*np.arange(N+1)
    fine_t = np.linspace(0.0, T, 801)

    gf_ref = saddle.exact_gradient_flow(x0, t)
    nf_ref = saddle.exact_newton_flow(x0, t)
    gf_dense = saddle.exact_gradient_flow(x0, fine_t)
    nf_dense = saddle.exact_newton_flow(x0, fine_t)
    ef, _ = forward_euler(saddle.gradient, x0, h, N)
    nd = newton_damped(saddle.gradient, saddle.hessian, x0, h, N)

    _assert_close(ef, np.column_stack((x0[0]*(1-h)**np.arange(N+1),
                                      x0[1]*(1+h)**np.arange(N+1))), 'EF sela')
    _assert_close(nd, (1-h)**np.arange(N+1)[:, None]*x0, 'Newton amortecido')
    _assert_close(np.array([saddle.gradient(x) for x in nf_ref]),
                  np.exp(-t)[:, None]*saddle.gradient(x0), 'decaimento gradiente Newton')
    assert saddle.value(x0) < 0
    assert saddle.value(nf_ref[-1]) > saddle.value(x0)

    traces = {
        'GF_exato': (t, gf_ref), 'Newton_fluxo_exato': (t, nf_ref),
        'EF_gradiente': (t, ef), 'Newton_amortecido': (t, nd),
    }
    rows = []
    for name, (times, X) in traces.items():
        for step, (ti, xi) in enumerate(zip(times, X)):
            rows.append(dict(metodo=name, iteracao=step, t=float(ti), h=h,
                             x=float(xi[0]), y=float(xi[1]),
                             f=saddle.value(xi),
                             norma_gradiente=float(np.linalg.norm(saddle.gradient(xi))),
                             distancia_ponto_critico=float(np.linalg.norm(xi)),
                             classificacao='ponto de sela; não é minimizador'))
    csv_write(out['tables']/'01_trajetorias_sela.csv', rows)

    # Três painéis: escalas de f separadas para revelar a subida em Newton.
    # Recorte geométrico é EXPLÍCITO; não oculta a excursão do GF.
    fig = plt.figure(figsize=(14.0, 5.6))
    grid = fig.add_gridspec(1, 3, width_ratios=(1.35, 1, 1), wspace=.34)
    ax_geo, ax_gf, ax_nf = [fig.add_subplot(grid[0, j]) for j in range(3)]
    ax_geo.plot(gf_dense[:,0], gf_dense[:,1], color='#313131', lw=2.2,
                label='Fluxo gradiente exato')
    ax_geo.plot(nf_dense[:,0], nf_dense[:,1], color='#ae6223', lw=2.1,
                label='Fluxo de Newton exato')
    ax_geo.plot(ef[:,0], ef[:,1], 'o--', color='#2166ad', markevery=3,
                ms=3.1, lw=1.2, label='EF do fluxo gradiente')
    ax_geo.plot(nd[:,0], nd[:,1], 's:', color='#b23843', markevery=3,
                ms=3.1, lw=1.4, label='Newton amortecido')
    ax_geo.plot(0, 0, 'kx', ms=8, mew=1.8, label='Sela')
    ax_geo.set_xlim(-.045, .56)
    ax_geo.set_ylim(-.12, 2.5)
    ax_geo.text(.03, .97, f'Janela: $x_2 \\leq 2{chr(44)}5$\nFluxo gradiente: $x_2(T)={gf_dense[-1,1]:.1f}$',
                ha='left', va='top', transform=ax_geo.transAxes, fontsize=8.7,
                color='.38', bbox=dict(facecolor='white', edgecolor='none', alpha=.88))
    ax_geo.set(xlabel='$x_1$', ylabel='$x_2$', title='(a) Geometria: origem é sela')
    geo_handles, geo_labels = ax_geo.get_legend_handles_labels()

    # O mesmo f inicial, MAS escalas verticais independentes (expressamente avisadas).
    gf_f_dense = np.array([saddle.value(x) for x in gf_dense])
    nf_f_dense = np.array([saddle.value(x) for x in nf_dense])
    gf_f_disc = np.array([saddle.value(x) for x in ef])
    nf_f_disc = np.array([saddle.value(x) for x in nd])
    ax_gf.plot(fine_t, gf_f_dense, color='#313131', lw=2.1, label='Fluxo exato')
    ax_gf.plot(t, gf_f_disc, color='#2166ad', ls='--', marker='o', markevery=4,
               ms=3.2, lw=1.15, label='Euler forward')
    ax_gf.axhline(0, color='.55', lw=.8)
    ax_gf.set(xlabel=r'Tempo $t=kh$ (EF)', ylabel=r'Valor de $f(x(t))$',
              title='(b) Fluxo gradiente: descida')
    ax_gf.legend(fontsize=8, loc='lower left', frameon=False)

    ax_nf.plot(fine_t, nf_f_dense, color='#ae6223', lw=2.1, label='Fluxo exato')
    ax_nf.plot(t, nf_f_disc, color='#b23843', ls='--', marker='s', markevery=4,
               ms=3.2, lw=1.15, label='Newton amortecido')
    ax_nf.axhline(0, color='.55', lw=.8)
    ax_nf.set_ylim(min(-.43, 1.1*saddle.value(x0)), .025)
    ax_nf.set(xlabel=r'Tempo $t=kh$ (Newton)', ylabel=r'Valor de $f(x(t))$',
              title='(c) Newton: aumento de $f$')
    ax_nf.legend(fontsize=8, loc='lower right', frameon=False)
    for ax in (ax_geo, ax_gf, ax_nf):
        ax.grid(alpha=.19)
        ax.spines[['top','right']].set_visible(False)
    fig.suptitle('Ponto de sela: Newton atrai sem minimizar a função objetivo',
                 fontsize=14, y=.99)
    fig.legend(geo_handles, geo_labels, loc='lower center', bbox_to_anchor=(.5,.075),
               ncol=5, fontsize=8.8, frameon=False)
    fig.text(.5,.019,r'Escalas verticais distintas em (b) e (c); em (a) exibe-se apenas $x_2 \leq 2.5$.',
             ha='center', va='bottom', fontsize=9, color='.36')
    fig.subplots_adjust(top=.86, bottom=.22, left=.065, right=.98)
    png(fig, out['figures']/'01_sela_fluxos_e_discretizacoes.png')

    steps = (0.5, 1.0, 1.5, 2.0, 2.1)
    n_steps = 18 if piloto else 32
    rows_steps = []
    signed_traces = {}
    for hh in steps:
        X = newton_damped(saddle.gradient, saddle.hessian, x0, hh, n_steps)
        factor = abs(1-hh)
        theory = float(np.linalg.norm(x0))*factor**np.arange(n_steps+1)
        observed = np.linalg.norm(X, axis=1)
        _assert_close(observed, theory, f'Newton h={hh}', atol=4e-11)
        signed_traces[hh] = X[:, 0]
        status = ('convergente' if factor<1 else
                  'fronteira oscilatória' if factor==1 else 'divergente')
        for k, (actual, expected) in enumerate(zip(observed, theory)):
            rows_steps.append(dict(h=hh, iteracao=k, t=hh*k, fator=1-hh,
                                   modulo_fator=factor, status_teorico=status,
                                   norma_ponto_critico=float(actual),
                                   norma_prevista=float(expected),
                                   coordenada_x1=float(X[k,0])))
    fig2, (ax_signed, ax_factor) = plt.subplots(1, 2, figsize=(12.5, 5.2))
    colors={.5:'#2166ad',1.:'#1c7a67',1.5:'#d27a1d',2.:'#b23843',2.1:'#763ba2'}
    # Primeiros passos: a coordenada com sinal mostra oscilações que a norma esconde.
    kshow=min(n_steps,8)
    for hh in steps:
        ax_signed.plot(range(kshow+1), signed_traces[hh][:kshow+1],
                       lw=1.7, marker='o', ms=3.8, color=colors[hh],
                       label=rf'$h={hh:g}$')
    ax_signed.axhline(0, color='.55', lw=.85)
    ax_signed.set(xlabel='Iteração externa $k$', ylabel='Coordenada $x_{1,k}$ (com sinal)',
                  title='(a) Convergência, alternância e divergência')
    ax_signed.legend(frameon=False, fontsize=9, ncol=3)

    hh_grid = np.linspace(0,2.4,300)
    ax_factor.plot(hh_grid, 1-hh_grid, color='#313131', lw=2.1,
                   label=r'Fator $1-h$')
    ax_factor.axhspan(-1,1,color='#6b9e8a',alpha=.10,label=r'$|1-h|<1$')
    for hh in steps:
        ax_factor.plot(hh,1-hh,'o',color=colors[hh],ms=7.5)
        offset=((-28,12) if hh==2. else (24,-13) if hh==2.1 else (0,8))
        ax_factor.annotate(rf'$h={hh:g}$',xy=(hh,1-hh),xytext=offset,
                           textcoords='offset points',fontsize=8.5,ha='center')
    ax_factor.axhline(0,color='.45',lw=.9)
    ax_factor.axhline(-1,color='.60',ls='--',lw=.95)
    ax_factor.axhline(1,color='.60',ls='--',lw=.95)
    ax_factor.set(xlim=(0,2.4),ylim=(-1.6,1.2),xlabel='Passo $h$',
                  ylabel=r'Fator de amplificação $1-h$',
                  title='(b) Região de estabilidade da quadrática')
    ax_factor.text(.03,.06,'$h=1$: solução em um passo.\n'
                   '$h=2$: alternância sem amortecimento.',
                   transform=ax_factor.transAxes,ha='left',va='bottom',
                   fontsize=8.8,color='.35')
    for ax in (ax_signed,ax_factor):
        ax.grid(alpha=.18)
        ax.spines[['top','right']].set_visible(False)
    fig2.suptitle('Newton amortecido na sela quadrática: fator exato $1-h$',
                  fontsize=14, y=.99)
    fig2.subplots_adjust(top=.86,bottom=.14,left=.08,right=.98,wspace=.25)
    png(fig2, out['figures']/'02_estabilidade_newton_amortecido.png')
    csv_write(out['tables']/'02_estabilidade_newton.csv', rows_steps)
    json_write(out['logs']/'config.json', dict(x0=x0.tolist(), T=T, h=h,
        n_steps=N, steps_newton=list(steps), n_steps_estabilidade=n_steps,
        referencias='soluções analíticas exatas',
        observacao='A origem é uma sela e f é ilimitada inferiormente; não interpretar como minimização.'))
    return rows, rows_steps




def _classic_trace(grad, hess, x0, *, max_steps=12, grad_tol=1e-12):
    """Newton clássico h=1 com parada no gradiente; contagem auditável."""
    x = np.asarray(x0, dtype=float).copy()
    traj = [x.copy()]
    for _ in range(max_steps):
        if np.linalg.norm(grad(x)) <= grad_tol:
            break
        x = x + np.linalg.solve(hess(x), -grad(x))
        if not np.isfinite(x).all():
            raise FloatingPointError('Newton clássico produziu estado não finito')
        traj.append(x.copy())
    return np.asarray(traj)


def experiment_implicit_harder(*, root=None, piloto=False):
    """Exemplo de Harder: Newton clássico versus primeiro passo implícito.

    Partindo de s0=1.6, o Newton clássico pode convergir para uma raiz
    distante (10*pi). Harder aproxima o primeiro passo por dez iterações
    de ponto fixo e depois retoma Newton clássico, convergindo para pi.
    Não há garantia geral de seleção da raiz mais próxima.
    """
    from src.problems import trigonometric_newton as tri
    from src.methods.newton import harder_fixed_point_step, harder_hybrid_scalar

    out = folders('exp4_newton_saddle', root=root)
    x0 = np.array([1.6])
    tol = 1e-12
    max_steps = 8 if piloto else 12
    classic = _classic_trace(tri.gradient, tri.hessian, x0,
                            max_steps=max_steps, grad_tol=tol)
    harder, harder_info = harder_hybrid_scalar(
        tri.gradient, tri.hessian, x0, max_steps=max_steps,
        derivative_threshold=0.5, inner_iterations=10, grad_tol=tol)
    if harder_info['status'] != 'Converged' or harder_info['implicit_steps'] != 1:
        raise RuntimeError('O exemplo híbrido de Harder não foi reproduzido')

    approx, fp_info = harder_fixed_point_step(
        tri.gradient, tri.hessian, x0, iterations=10)
    np.testing.assert_allclose(harder[1], approx, atol=1e-14)
    np.testing.assert_allclose(approx, [2.707395699679356], atol=2e-9)
    np.testing.assert_allclose(classic[-1], [10*np.pi], atol=1e-9)
    np.testing.assert_allclose(harder[-1], [np.pi], atol=1e-9)

    # As iterações internas podem ser auditadas; não são passos externos.
    csv_write(out['tables']/'03_harder_ponto_fixo.csv', [dict(
        iteracao_interna=r['j'], aproximacao_y=r['y'],
        residuo_implicito=r['residual'],
        valor_absoluto_residuo=abs(r['residual']),
        variacao_entre_aproximacoes=r['delta'])
        for r in fp_info['values']])

    trajectories = {'Classico': classic, 'Harder_hibrido': harder}
    rows = []
    for name, X in trajectories.items():
        for k, x in enumerate(X):
            record = harder_info['updates'][k-1] if name == 'Harder_hibrido' and k > 0 else None
            xvalue = float(x[0])
            rows.append(dict(
                metodo=name, iteracao=k, s=xvalue,
                f=tri.value(x), grad_abs=abs(float(tri.gradient(x)[0])),
                distancia_a_pi=abs(xvalue-np.pi),
                distancia_ao_critico_mais_proximo=float(
                    np.min(np.abs(xvalue-np.arange(-5, 15)*np.pi))),
                multiplo_pi_mais_proximo=int(round(xvalue/np.pi)),
                residuo_passo=record.get('implicit_residual') if record else None,
                hess_avaliacoes_residuo=record['hessian_evals'] if record else (1 if k else 0),
                jacobianas_internas=0,
                avaliacoes_residuo=record['inner_iterations'] if record else 0,
                tipo_atualizacao=record['method'] if record else ('explicit' if k else 'inicio')))
    csv_write(out['tables']/'03_harder_iteracoes.csv', rows)
    json_write(out['logs']/'03_harder_config.json', dict(
        fonte='Harder, ECE 204, slides 4--9',
        equacao='sin(s)=0', s0=1.6, limiar_derivada=0.5,
        regra='Se |cos(s_k)|<0.5: 10 iteracoes de ponto fixo; caso contrario, Newton classico',
        primeiro_passo={name:float(X[1,0]) for name,X in trajectories.items()},
        ponto_critico_final={name:float(X[-1,0]) for name,X in trajectories.items()},
        passo_implicito_aproximado=float(approx[0]),
        residuo_primeiro_passo=float(fp_info['residual']),
        iteracoes_internas_primeiro_passo=fp_info['iterations'],
        estrategia_hibrida=dict(status=harder_info['status'],
            passos_implicitos_aproximados=harder_info['implicit_steps'],
            passos_explicitos=harder_info['explicit_steps'],
            chamadas_hessiana=harder_info['total_hess_evals']),
        nota='O exemplo ilustra uma raiz proxima, nao uma garantia de encontrá-la.'))

    # Dois painéis: destino das iterações e distância à raiz próxima.
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(11.8, 4.6))
    styles = [('Classico', 'Newton clássico', '#356da8', 'o'),
              ('Harder_hibrido', 'Passo implícito + Newton', '#ba593a', 's')]
    for name, label, color, marker in styles:
        xvals = trajectories[name][:,0]
        k = np.arange(xvals.size)
        ax.plot(k, xvals, '-'+marker, color=color, ms=5, lw=1.9, label=label)
        bx.semilogy(k, np.maximum(np.abs(xvals-np.pi), 1e-15),
                    '-'+marker, color=color, ms=5, lw=1.9, label=label)
    ax.axhline(np.pi, color='#888888', ls='--', lw=1., label=r'Raiz próxima $\pi$')
    ax.axhline(10*np.pi, color='#888888', ls=':', lw=1., label=r'Raiz distante $10\pi$')
    ax.set(xlabel='Iteração $k$', ylabel=r'$s_k$',
           title='(a) Qual raiz cada estratégia alcança?')
    ax.legend(frameon=False, fontsize=8.5, loc='center right')
    bx.set(xlabel='Iteração $k$', ylabel=r'Distância $|s_k-\pi|$',
           title=r'(b) Aproximação à raiz mais próxima $\pi$')
    bx.legend(frameon=False, fontsize=8.5, loc='center right')
    for plot in (ax, bx):
        plot.grid(alpha=.22, which='both')
        plot.spines[['top', 'right']].set_visible(False)
        plot.set_xlim(left=0)
    fig.suptitle(r'Exemplo de Harder: $\sin(s)=0$, $s_0=1{,}6$', fontsize=13.5)
    fig.text(.5, .018,
             r'Harder: 10 iterações internas apenas no primeiro passo; depois, Newton clássico.',
             ha='center', fontsize=9.2, color='.32')
    fig.subplots_adjust(top=.83, bottom=.20, left=.085, right=.985, wspace=.27)
    png(fig, out['figures']/'03_newton_implicito_harder.png')
    obsolete = out['figures']/'03b_raizes_e_ramos_implícitos.png'
    if obsolete.exists():
        obsolete.unlink()
    return rows, harder_info


def experiment_quadratic_local_implicit(*,root=None,piloto=False):
    """Taxas locais de ordem 2 em função acoplada, e custos internos."""
    from src.problems.coupled_nonquadratic import CoupledNonQuadratic
    from src.methods.newton import implicit_newton, implicit_newton_step
    p = CoupledNonQuadratic(2.0,0.35)
    out=folders('exp4_newton_saddle',root=root)
    target=np.zeros(2)
    direction=np.array([1.,.8]); direction/=np.linalg.norm(direction)
    radii=np.geomspace(.015,.60,12 if piloto else 20)
    rows=[]
    errs_classic=[]; errs_implicit=[]
    for r in radii:
        x=r*direction
        xc=x+np.linalg.solve(p.hessian(x),-p.gradient(x))
        yi,record=implicit_newton_step(p.gradient,p.hessian,x,
                                      jacobian=p.implicit_newton_jacobian)
        if not record['success']:
            raise RuntimeError('Não foi encontrada a raiz local: '+str(r))
        ec=float(np.linalg.norm(xc-target)); ei=float(np.linalg.norm(yi-target))
        errs_classic.append(ec); errs_implicit.append(ei)
        for name,err,he,jac,res in [('Classico',ec,1,0,0.),
                                     ('Implicito',ei,record['hess_evals'],
                                      record['jac_evals'],record['residual'])]:
            rows.append(dict(metodo=name, erro_inicial=float(r),
                             erro_um_passo=err, razao_quadratica=err/r**2,
                             hess_avaliacoes_residuo=he,jacobianas_internas=jac,
                             residuo_implicito=res))
    csv_write(out['tables']/'04_taxa_local_um_passo.csv',rows)
    # Ajuste somente na janela local; as taxas são observadas, não impostas.
    mask=radii<=.12
    slopes={
        'Classico':float(np.polyfit(np.log(radii[mask]),np.log(np.array(errs_classic)[mask]),1)[0]),
        'Implicito':float(np.polyfit(np.log(radii[mask]),np.log(np.array(errs_implicit)[mask]),1)[0])}

    x0=np.array([.7,.42]); max_steps=8
    classic=_classic_trace(p.gradient,p.hessian,x0,max_steps=max_steps,grad_tol=1e-13)
    implicit,info=implicit_newton(p.gradient,p.hessian,x0,max_steps,
                                  jacobian=p.implicit_newton_jacobian,grad_tol=1e-13)
    if info['status']=='Root Failure':
        raise RuntimeError('Falha na trajetória implícita local')
    trajectory_rows=[]
    for name,X in [('Classico',classic),('Implicito',implicit)]:
        cost=0
        for k,x in enumerate(X):
            record=info['inner_records'][k-1] if k>0 and name=='Implicito' else None
            if k:
                cost+=int(record['hess_evals']+record['jac_evals'] if record else 1)
            trajectory_rows.append(dict(metodo=name,iteracao=k,
                                        erro=float(np.linalg.norm(x)),
                                        norma_gradiente=float(np.linalg.norm(p.gradient(x))),
                                        f=p.value(x),
                                        custo_acumulado_hess_jac=cost,
                                        hess_avaliacoes_residuo=record['hess_evals'] if record else int(k>0),
                                        jacobianas_internas=record['jac_evals'] if record else 0,
                                        residuo_passo=record['residual'] if record else 0.))
    csv_write(out['tables']/'04_trajetorias_quadraticas_locais.csv',trajectory_rows)
    json_write(out['logs']/'04_quadratica_local_config.json',dict(
        funcao='g_kappa,epsilon acoplada', kappa=p.kappa,epsilon=p.epsilon,
        x0=x0.tolist(), r_min=float(min(radii)),r_max=float(max(radii)),
        n_radii=len(radii),ajuste_local_r_max=.12,slopes=slopes,
        seed='passo clássico de Newton, sem conhecimento da raiz',
        criterio_gradiente=1e-13,status_implicit=info['status'],
        nota='O custo de jacobianas internas inclui derivadas adicionais não representadas pela contagem de Hessianas.'))

    fig,axes=plt.subplots(1,2,figsize=(12.8,5.0))
    a,b=axes
    grid=np.geomspace(.012,.7,80)
    # Linha ilustrativa de referência com ordem 2; não é um ajuste aos dados.
    a.loglog(grid, .43*grid**2,color='.5',ls='--',lw=1.25,
             label=r'Referência $C r^2$')
    for name,errs,col,mark in [
        ('Clássico',errs_classic,'#27669a','o'),
        ('Implícito',errs_implicit,'#ba4c40','s')]:
        a.loglog(radii,errs,marker=mark,ms=4.0,lw=1.65,color=col,
                 label=f'{name}: inclinação local {slopes["Classico" if name=="Clássico" else "Implicito"]:.2f}')
    a.set(xlabel=r'Erro inicial $\|x_0-x^*\|$',ylabel=r'Erro após um passo $\|x_1-x^*\|$',
          title='(a) Verificação da ordem quadrática')
    a.legend(frameon=False,fontsize=8.6)
    for name,X,col,mark in [('Clássico',classic,'#27669a','o'),
                            ('Implícito',implicit,'#ba4c40','s')]:
        err=np.linalg.norm(X,axis=1)
        b.semilogy(range(len(X)),np.maximum(err,1e-17),marker=mark,lw=1.65,
                   ms=4.5,color=col,label=name)
    b.axhline(1e-13,ls=':',color='.55',lw=1.,label='Escala de parada')
    b.set(xlabel='Iteração externa $k$',ylabel=r'$\|x_k-x^*\|$',
          title='(b) Erro em uma trajetória não quadrática')
    b.legend(frameon=False,fontsize=8.6)
    for ax in axes:
        ax.grid(alpha=.16,which='both')
        ax.spines[['top','right']].set_visible(False)
    fig.suptitle('Convergência local: Newton clássico e variante implícita',fontsize=14,y=.99)
    fig.subplots_adjust(wspace=.28,bottom=.13,top=.86,left=.085,right=.98)
    png(fig,out['figures']/'04_convergencia_quadratica_local.png')
    return rows,trajectory_rows,slopes


def _case_trajectory(problem, initial, metodo, *, tolerance=1e-12, max_steps=12):
    """Executa Newton até uma mesma tolerância externa para ambos os métodos."""
    from src.methods.newton import implicit_newton

    if metodo == 'Classico':
        X = _classic_trace(problem.gradient, problem.hessian, initial,
                           max_steps=max_steps, grad_tol=tolerance)
        extra = dict(estado='Converged' if np.linalg.norm(problem.gradient(X[-1])) <= tolerance
                     else 'Max Steps',
                     avaliacoes_solver_nfev=0, avaliacoes_residuo_interno=0,
                     avaliacoes_jacobiana_interna=0, residuo_maximo_interno=0.)
    elif metodo == 'Implicito':
        X, info = implicit_newton(problem.gradient, problem.hessian, initial, max_steps,
                                  jacobian=problem.implicit_newton_jacobian,
                                  grad_tol=tolerance)
        extra = dict(estado=info['status'],
                     avaliacoes_solver_nfev=sum(int(r['nfev']) for r in info['inner_records']),
                     avaliacoes_residuo_interno=info['total_residual_evals'],
                     avaliacoes_jacobiana_interna=info['total_jac_evals'],
                     residuo_maximo_interno=info['max_implicit_residual'])
    else:
        raise ValueError(f'Método desconhecido: {metodo}')
    if extra['estado'] != 'Converged':
        raise RuntimeError(f'{metodo}: {extra["estado"]} em {type(problem).__name__}')
    if np.linalg.norm(problem.gradient(X[-1])) > tolerance:
        raise AssertionError(f'{metodo} não atingiu a tolerância especificada')
    return X, extra


def experiment_nonquadratic_saddle(*, root=None, piloto=False):
    """Demonstra convergência local em uma sela de Hessiana variável."""
    from src.problems.nonquadratic_saddle import NonquadraticSaddle

    out = folders('exp4_newton_saddle', root=root)
    problem = NonquadraticSaddle(kappa=2., epsilon=.30)
    x0 = np.array([.6, .45])
    tolerance = 1e-12
    max_steps = 10
    methods = ('Classico', 'Implicito')
    trajectories = {}
    rows = []
    for method in methods:
        X, extra = _case_trajectory(problem, x0, method, tolerance=tolerance,
                                     max_steps=max_steps)
        trajectories[method] = X
        for k, x in enumerate(X):
            rows.append(dict(metodo=method, iteracao=k,
                             x1=float(x[0]), x2=float(x[1]),
                             distancia_sela=float(np.linalg.norm(x)),
                             norma_gradiente=float(np.linalg.norm(problem.gradient(x))),
                             valor_f=problem.value(x),
                             erro_total_iteracoes=len(X)-1,
                             tipo_ponto='sela não degenerada'))
    csv_write(out['tables']/'05_sela_nao_quadratica.csv', rows)
    json_write(out['logs']/'05_sela_nao_quadratica_config.json', dict(
        equacao='f=(x1^2-kappa*x2^2)/2+epsilon*(sin(x1+x2)-(x1+x2))',
        kappa=problem.kappa, epsilon=problem.epsilon, x0=x0.tolist(),
        tolerancia_gradiente=tolerance, max_passos=max_steps,
        seed_implicito='passo de Newton clássico, sem usar a solução conhecida',
        hessiana_origem=problem.hessian(np.zeros(2)).tolist(),
        determinante_hessiana='-kappa + (kappa-1)*epsilon*sin(x1+x2) < 0',
        ponto_critico=[0., 0.], classificacao='sela não degenerada'))

    fig, (ax_geo, ax_grad, ax_err) = plt.subplots(
        1, 3, figsize=(14.2, 4.65), gridspec_kw=dict(width_ratios=[1.20, 1, 1]))
    xx, yy = np.meshgrid(np.linspace(-.24, .78, 140), np.linspace(-.28, .67, 140))
    zz = (0.5*(xx**2-problem.kappa*yy**2)
          + problem.epsilon*(np.sin(xx+yy)-(xx+yy)))
    ax_geo.contour(xx, yy, zz,
                   levels=[-.35,-.25,-.15,-.08,-.03,0.,.025,.06,.12,.20],
                   linewidths=.8, alpha=.58)
    styles = [('Classico', 'Newton clássico', 'o'),
              ('Implicito', 'Newton implícito', 's')]
    for name, label, marker in styles:
        X = trajectories[name]
        ax_geo.plot(X[:, 0], X[:, 1], '-' + marker, lw=1.8,
                    markersize=4.3, label=label)
        k = np.arange(len(X))
        gradient_norm = np.array([np.linalg.norm(problem.gradient(x)) for x in X])
        ax_grad.semilogy(k, np.maximum(gradient_norm, 1e-16), '-' + marker,
                         lw=1.85, ms=5, label=label)
        ax_err.semilogy(k, np.maximum(np.linalg.norm(X, axis=1), 1e-16),
                        '-' + marker, lw=1.85, ms=5, label=label)
    ax_geo.scatter([0], [0], marker='x', s=68, c='black', zorder=5)
    ax_geo.annotate(r'$x^*=0$ (sela)', (0.,0.), xytext=(10,-22),
                    textcoords='offset points', fontsize=9)
    ax_geo.scatter([x0[0]], [x0[1]], marker='*', s=90, c='black', zorder=6)
    ax_geo.set(xlabel=r'$x_1$', ylabel=r'$x_2$',
               title='(a) Trajetórias e curvas de nível')
    ax_geo.set_aspect('equal', adjustable='box')
    ax_grad.axhline(tolerance, ls=':', lw=1.0, label='Tolerância externa')
    ax_grad.set(xlabel='Iteração externa $k$', ylabel=r'$\|\nabla f(x_k)\|$',
                title='(b) Condição de ponto crítico')
    ax_err.set(xlabel='Iteração externa $k$', ylabel=r'$\|x_k-x^*\|$',
               title='(c) Distância à sela')
    for ax in (ax_geo, ax_grad, ax_err):
        ax.grid(alpha=.17, which='both')
        ax.spines[['top','right']].set_visible(False)
    ax_geo.legend(frameon=False, fontsize=8.8, loc='upper left')
    ax_grad.legend(frameon=False, fontsize=8.5)
    fig.suptitle('Newton em uma sela não quadrática: convergência ao ponto crítico',
                 y=.985, fontsize=13.4)
    fig.text(.5,.015, r'$\kappa=2$, $\varepsilon=0{,}30$; o ponto crítico $x^*=0$ não é um minimizador.',
             ha='center', fontsize=9.0, color='.35')
    fig.subplots_adjust(top=.82, bottom=.21, left=.07, right=.975, wspace=.34)
    png(fig, out['figures']/'05_sela_nao_quadratica.png')
    return rows, trajectories


def experiment_newton_timing(*, root=None, piloto=False):
    """Mede tempo de CPU aparente (parede) em execuções repetidas e comparáveis.

    Mede somente as chamadas dos métodos, nunca a criação de figuras ou CSV.
    Mesma tolerância de ||grad f||, x0 e limite de iterações em cada caso.
    Não atribuir significância de hardware independente a tempos tão pequenos.
    """
    import platform
    import sys
    from time import perf_counter_ns
    from src.problems.coupled_nonquadratic import CoupledNonQuadratic
    from src.problems.nonquadratic_saddle import NonquadraticSaddle

    out = folders('exp4_newton_saddle', root=root)
    cases = [
        ('Acoplada convexa', CoupledNonQuadratic(kappa=2., epsilon=.35),
         np.array([.7,.42])),
        ('Sela não quadrática', NonquadraticSaddle(kappa=2., epsilon=.30),
         np.array([.6,.45])),
    ]
    tolerance = 1e-12
    max_steps = 12
    n_rounds = 7 if piloto else 31
    calls_per_round = 3 if piloto else 10
    samples, summaries = [], []
    for case_name, problem, x0 in cases:
        methods = ('Classico', 'Implicito')
        baseline = {}
        for method in methods:
            # Aquecimento separado para não medir carregamento inicial do SciPy.
            for _ in range(3):
                X, extra = _case_trajectory(problem, x0, method,
                                             tolerance=tolerance, max_steps=max_steps)
            baseline[method] = dict(trajetoria=X, extra=extra)
        elapsed = {method: [] for method in methods}
        for rep in range(n_rounds):
            # Alterna a ordem de execução para limitar efeitos sistemáticos.
            for method in (methods if rep % 2 == 0 else methods[::-1]):
                start = perf_counter_ns()
                for _ in range(calls_per_round):
                    X, extra = _case_trajectory(problem, x0, method,
                                                 tolerance=tolerance,
                                                 max_steps=max_steps)
                time_ns = perf_counter_ns()-start
                milliseconds_per_call = time_ns / calls_per_round / 1e6
                elapsed[method].append(milliseconds_per_call)
                samples.append(dict(caso=case_name, metodo=method,
                                    rodada=rep+1, repeticoes_no_bloco=calls_per_round,
                                    tempo_medio_ms=milliseconds_per_call,
                                    status=extra['estado']))
                if not np.allclose(X, baseline[method]['trajetoria'], rtol=0, atol=2e-12):
                    raise AssertionError('Trajetória do método mudou entre repetições')
        for method in methods:
            X = baseline[method]['trajetoria']
            extra = baseline[method]['extra']
            t = np.asarray(elapsed[method])
            summaries.append(dict(
                caso=case_name, metodo=method,
                status=extra['estado'],
                iteracoes_externas=len(X)-1,
                avaliacoes_solver_nfev=extra['avaliacoes_solver_nfev'],
                avaliacoes_residuo_interno=extra['avaliacoes_residuo_interno'],
                avaliacoes_jacobiana_interna=extra['avaliacoes_jacobiana_interna'],
                norma_gradiente_final=float(np.linalg.norm(problem.gradient(X[-1]))),
                erro_final_ao_ponto_critico=float(np.linalg.norm(X[-1])),
                tempo_mediano_ms=float(np.median(t)),
                tempo_q1_ms=float(np.percentile(t,25)),
                tempo_q3_ms=float(np.percentile(t,75)),
                numero_rodadas=n_rounds, chamadas_por_rodada=calls_per_round,
                tolerancia_gradiente=tolerance,
                observacao='Tempo de execução medido, não tempo contínuo da EDO'))
    csv_write(out['tables']/'06_tempo_repeticoes.csv', samples)
    csv_write(out['tables']/'06_tempo_resumo.csv', summaries)
    json_write(out['logs']/'06_tempo_config.json', dict(
        fonte_relogio='time.perf_counter_ns', tempo='Tempo de parede (wall-clock)',
        python=sys.version.split()[0], plataforma=platform.platform(),
        processor=platform.processor(), numero_rodadas=n_rounds,
        chamadas_por_rodada=calls_per_round,
        aquecimentos_por_metodo=3, tolerancia_gradiente=tolerance,
        max_passos_externos=max_steps,
        exclui='tempo de desenho e escrita de arquivos',
        aviso='Medição ilustrativa; reexecutar no computador usado no TCC. '
              'Tempos pequenos são sensíveis a hardware, ruído e implementação.'))

    # O gráfico antigo de "unidades de trabalho" não deve persistir como figura vigente.
    old_figure = out['figures']/'05_custo_newton_implicito.png'
    if old_figure.exists():
        old_figure.unlink()
    old_csv = out['tables']/'05_custo_comparativo.csv'
    if old_csv.exists():
        old_csv.unlink()
    return summaries


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--piloto',action='store_true',help='Execução rápida de verificação')
    parser.add_argument('--analise',
        choices=['todos','sela','harder','local','sela_nq','tempo'],
        default='todos')
    args=parser.parse_args()
    if args.analise in ('todos','sela'):
        traces,steps=experiment_saddle(piloto=args.piloto)
        print(f'Sela quadrática: {len(traces)} estados; {len(steps)} comparações')
    if args.analise in ('todos','harder'):
        rows,info=experiment_implicit_harder(piloto=args.piloto)
        print(f'Harder: {len(rows)} estados, híbrido: {info["iterations"]} passos externos')
    if args.analise in ('todos','local'):
        rows,trajectories,slopes=experiment_quadratic_local_implicit(piloto=args.piloto)
        print(f'Convergência local acoplada: inclinações {slopes}')
    if args.analise in ('todos','sela_nq'):
        rows, trajectories=experiment_nonquadratic_saddle(piloto=args.piloto)
        print('Sela não quadrática:', {k:len(v)-1 for k,v in trajectories.items()})
    if args.analise in ('todos','tempo'):
        records=experiment_newton_timing(piloto=args.piloto)
        for row in records:
            print(f'Tempo {row["caso"]}, {row["metodo"]}: '
                  f'{row["tempo_mediano_ms"]:.4f} ms mediano; '
                  f'{row["iteracoes_externas"]} passos externos')


if __name__=='__main__':
    main()
