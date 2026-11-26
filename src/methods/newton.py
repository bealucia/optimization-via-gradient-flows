"""Newton clássico, híbrido de Harder e resolução exata da equação implícita.

O híbrido dos slides alterna um passo implícito APROXIMADO por ponto fixo
e Newton explícito. A extensão resolve H(y)(y-x)+grad f(x)=0 numericamente
e pode selecionar ramos diferentes. Nenhum método forma inversas explícitas.
"""
import numpy as np


def newton_damped(grad_f, hess_f, x0, h, n_steps):
    x = np.asarray(x0, dtype=float).copy()
    if x.ndim != 1 or x.size == 0 or not np.all(np.isfinite(x)):
        raise ValueError('x0 inválido')
    if not (np.isfinite(h) and h > 0):
        raise ValueError('Passo h deve ser finito e positivo')
    if not isinstance(n_steps, (int, np.integer)) or n_steps < 0:
        raise ValueError('n_steps deve ser inteiro não negativo')
    traj = [x.copy()]
    for _ in range(n_steps):
        g = np.asarray(grad_f(x), dtype=float)
        H = np.asarray(hess_f(x), dtype=float)
        if g.shape != x.shape or H.shape != (x.size, x.size):
            raise ValueError('Dimensões inválidas de gradiente ou Hessiana')
        if not (np.all(np.isfinite(g)) and np.all(np.isfinite(H))):
            raise FloatingPointError('Gradiente ou Hessiana inválidos')
        # Resolve H d = -g; se H singular, a exceção é propagada ao chamador.
        direction = np.linalg.solve(H, -g)
        x = x + h*direction
        if not np.all(np.isfinite(x)):
            raise FloatingPointError('Newton amortecido produziu estado não finito')
        traj.append(x.copy())
    return np.asarray(traj)


def implicit_newton_step(grad_f, hess_f, x, *, seed=None, jacobian=None,
                         xtol=1e-12, maxfev=250):
    """Resolução numérica (extensão) da equação implícita de Harder para grad f(x)=0.

    Resolve H(y)(y-x)+grad f(x)=0 escolhendo a raiz pelo *seed*.
    Não é Euler backward aplicado ao fluxo de Newton. Podem existir
    várias raízes; 'success' só certifica o resíduo da raiz encontrada.

    jacobian(x,y), quando fornecida, devolve D_y[H(y)(y-x)].
    Sem ela scipy.optimize.root aproxima a Jacobiana numericamente.
    """
    from scipy.optimize import root

    x = np.asarray(x, dtype=float)
    if x.ndim != 1 or not x.size or not np.isfinite(x).all():
        raise ValueError('x deve ser um vetor finito não vazio')
    g0 = np.asarray(grad_f(x), dtype=float)
    if g0.shape != x.shape or not np.isfinite(g0).all():
        raise ValueError('gradiente com dimensão/valores inválidos')
    H0 = np.asarray(hess_f(x), dtype=float)
    if H0.shape != (x.size, x.size) or not np.isfinite(H0).all():
        raise ValueError('Hessiana com dimensão/valores inválidos')
    if seed is None:
        seed = x + np.linalg.solve(H0, -g0)
    seed = np.asarray(seed, dtype=float)
    if seed.shape != x.shape or not np.isfinite(seed).all():
        raise ValueError('seed com dimensão/valores inválidos')
    if not (np.isfinite(xtol) and xtol > 0 and isinstance(maxfev, int) and maxfev > 0):
        raise ValueError('xtol e maxfev inválidos')

    calls = {'hess': 1, 'jac': 0, 'residual': 0}

    def residual(y):
        yy = np.asarray(y, dtype=float)
        H = np.asarray(hess_f(yy), dtype=float)
        calls['hess'] += 1
        calls['residual'] += 1
        return H @ (yy-x) + g0

    def jac(y):
        yy = np.asarray(y, dtype=float)
        J = np.asarray(jacobian(x, yy), dtype=float)
        calls['jac'] += 1
        if J.shape != (x.size, x.size) or not np.isfinite(J).all():
            raise ValueError('Jacobiana do resíduo implícito inválida')
        return J

    result = root(residual, seed, jac=jac if jacobian is not None else None,
                  method='hybr', options={'xtol': xtol, 'maxfev': maxfev})
    y = np.asarray(result.x, dtype=float)
    rr = float(np.linalg.norm(residual(y)))
    criterion = max(1e-14, 2e-12*float(np.linalg.norm(g0)))
    success = bool(np.isfinite(y).all() and rr <= criterion)
    info = dict(success=success, scipy_success=bool(result.success),
                residual=rr, tolerance=criterion,
                grad_evals=1, hess_evals=calls['hess'],
                jac_evals=calls['jac'], residual_evals=calls['residual'],
                nfev=int(result.nfev), njev=int(getattr(result, 'njev', 0)),
                seed_distance=float(np.linalg.norm(seed-x)),
                displacement=float(np.linalg.norm(y-x)),
                message=str(result.message))
    return y, info


def implicit_newton(grad_f, hess_f, x0, n_steps, *, seed_function=None,
                    jacobian=None, xtol=1e-12, maxfev=250, grad_tol=0.0):
    """Iterações do Newton implícito em um ramo selecionado pelo seed.

    Retorna (trajetória, info). Falhas internas são registradas e
    interrompem as iterações; nunca são tratadas como convergência.
    """
    x = np.asarray(x0, dtype=float).copy()
    if x.ndim != 1 or not x.size or not np.isfinite(x).all():
        raise ValueError('x0 inválido')
    if not isinstance(n_steps, (int, np.integer)) or n_steps < 0:
        raise ValueError('n_steps inválido')
    if grad_tol < 0 or not np.isfinite(grad_tol):
        raise ValueError('grad_tol inválido')
    traj = [x.copy()]
    records = []
    status = 'Fixed Steps'
    for k in range(int(n_steps)):
        if np.linalg.norm(grad_f(x)) <= grad_tol:
            status = 'Converged'
            break
        seed = seed_function(k, x.copy()) if seed_function is not None else None
        y, record = implicit_newton_step(
            grad_f, hess_f, x, seed=seed, jacobian=jacobian,
            xtol=xtol, maxfev=maxfev)
        record = dict(record, step=k+1, grad_norm=float(np.linalg.norm(grad_f(y))))
        records.append(record)
        if not record['success']:
            status = 'Root Failure'
            break
        x = y
        traj.append(x.copy())
    if np.linalg.norm(grad_f(x)) <= grad_tol and grad_tol > 0:
        status = 'Converged'
    info = dict(status=status, iterations=len(traj)-1, inner_records=records,
                total_grad_evals=sum(r['grad_evals'] for r in records),
                total_hess_evals=sum(r['hess_evals'] for r in records),
                total_jac_evals=sum(r['jac_evals'] for r in records),
                total_residual_evals=sum(r['residual_evals'] for r in records),
                max_implicit_residual=max((r['residual'] for r in records), default=0.))
    return np.asarray(traj), info


def harder_fixed_point_step(grad_f, hess_f, x, *, iterations=10,
                            tolerance=None, derivative_floor=1e-14):
    """Iteração de ponto fixo ESCALAR dos slides de D. W. Harder (p. 6--8).

    Para a equação g(s)=0, calcula y[j+1]=s-g(s)/g'(y[j]), y[0]=s.
    O número de iterações determina uma aproximação: NÃO assegura que a
    equação implícita g'(y)(y-s)+g(s)=0 tenha sido resolvida exatamente.
    O registro inclui todas as aproximações e os respectivos resíduos.
    """
    x = np.asarray(x, dtype=float)
    if x.shape != (1,) or not np.isfinite(x).all():
        raise ValueError('O ponto fixo de Harder é definido aqui para equação escalar')
    if not isinstance(iterations, (int, np.integer)) or iterations < 1:
        raise ValueError('iterations deve ser inteiro positivo')
    if tolerance is not None and (not np.isfinite(tolerance) or tolerance <= 0):
        raise ValueError('tolerance inválida')
    if not np.isfinite(derivative_floor) or derivative_floor <= 0:
        raise ValueError('derivative_floor inválido')
    s = float(x[0]); g = float(np.asarray(grad_f(x), dtype=float).item())
    y = s
    records = [dict(j=0, y=y, residual=float(np.asarray(hess_f(np.array([y]))).item()*(y-s)+g),
                    delta=None)]
    converged = False
    for j in range(1, int(iterations)+1):
        deriv = float(np.asarray(hess_f(np.array([y])), dtype=float).item())
        if not np.isfinite(deriv) or abs(deriv) <= derivative_floor:
            raise ArithmeticError(f'Derivada muito pequena na iteração interna {j}')
        next_y = s - g/deriv
        if not np.isfinite(next_y):
            raise ArithmeticError('Iteração de ponto fixo gerou valor não finito')
        next_deriv = float(np.asarray(hess_f(np.array([next_y])), dtype=float).item())
        residual = next_deriv*(next_y-s)+g
        delta = abs(next_y-y)
        records.append(dict(j=j, y=float(next_y), residual=float(residual), delta=float(delta)))
        y = float(next_y)
        if tolerance is not None and delta <= tolerance*(1+abs(y)):
            converged = True
            break
    info = dict(iterations=len(records)-1, values=records,
                residual=abs(records[-1]['residual']),
                fixed_point_converged=converged,
                gradient_evals=1,
                hessian_evals=2*len(records)-1,  # semente, denominadores e resíduos
                method='harder_fixed_point',
                note='Passo implícito aproximado; resíduo não é necessariamente pequeno')
    return np.array([y], dtype=float), info


def harder_hybrid_scalar(grad_f, hess_f, x0, *, max_steps=12,
                         derivative_threshold=0.5, inner_iterations=10,
                         grad_tol=1e-12):
    """Estratégia HÍBRIDA escalar dos slides: explícito se |g'(s)|>=0,5.

    Se |g'(s)|<0,5, realiza aproximação por iteração de ponto fixo
    iniciada em s. No exemplo publicado, 10 iterações internas produzem
    s1 aproximadamente 2.7073957; depois retoma-se o Newton explícito.
    O limiar 0.5 é uma heurística do material, não garantia de convergência.
    """
    x = np.asarray(x0, dtype=float).copy()
    if x.shape != (1,) or not np.isfinite(x).all():
        raise ValueError('A estratégia apresentada por Harder é escalar')
    if not isinstance(max_steps, (int,np.integer)) or max_steps < 0:
        raise ValueError('max_steps inválido')
    if not np.isfinite(derivative_threshold) or derivative_threshold <= 0:
        raise ValueError('derivative_threshold inválido')
    if not np.isfinite(grad_tol) or grad_tol <= 0:
        raise ValueError('grad_tol inválido')
    trajectory = [x.copy()]; updates = []; status = 'Max Steps'
    for k in range(int(max_steps)):
        g = float(np.asarray(grad_f(x), dtype=float).item())
        if abs(g) <= grad_tol:
            status = 'Converged'
            break
        derivative = float(np.asarray(hess_f(x), dtype=float).item())
        if not np.isfinite(derivative):
            status = 'Derivative Failure'
            break
        if abs(derivative) >= derivative_threshold:
            y = np.array([float(x[0]-g/derivative)])
            record = dict(step=k+1, method='explicit', initial=float(x[0]),
                          final=float(y[0]), inner_iterations=0,
                          hessian_evals=1, gradient_evals=1,
                          implicit_residual=None, inner_trace=[])
        else:
            try:
                y, info = harder_fixed_point_step(grad_f,hess_f,x,
                                                  iterations=inner_iterations)
            except ArithmeticError as exc:
                status = 'Fixed Point Failure'
                updates.append(dict(step=k+1,method='implicit_fixed_point',
                                    message=str(exc)))
                break
            record = dict(step=k+1, method='implicit_fixed_point',
                          initial=float(x[0]),final=float(y[0]),
                          inner_iterations=info['iterations'],
                          hessian_evals=info['hessian_evals']+1,  # inclui inspeção do limiar
                          gradient_evals=info['gradient_evals']+1,
                          implicit_residual=info['residual'],
                          inner_trace=info['values'])
        if not np.isfinite(y).all():
            status = 'Nonfinite Step'
            break
        updates.append(record); trajectory.append(y.copy()); x=y
    else:
        if abs(float(np.asarray(grad_f(x),dtype=float).item()))<=grad_tol:
            status='Converged'
    result = dict(status=status, iterations=len(trajectory)-1,
                  updates=updates,
                  total_hess_evals=sum(r.get('hessian_evals',0) for r in updates),
                  total_grad_evals=sum(r.get('gradient_evals',0) for r in updates),
                  implicit_steps=sum(r.get('method')=='implicit_fixed_point' for r in updates),
                  explicit_steps=sum(r.get('method')=='explicit' for r in updates),
                  threshold=float(derivative_threshold),
                  inner_iterations=int(inner_iterations))
    return np.asarray(trajectory), result
