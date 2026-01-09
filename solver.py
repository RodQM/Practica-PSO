import numpy as np

# ----------------------------
# Problema CSTR (igual que tu hoja)
# ----------------------------

def objective(x: np.ndarray) -> float:
    x1,x2,x3,x4,x5,x6,x7,x8 = x
    return (
        0.4*(x1**0.67)*(x7**(-0.67)) +
        0.4*(x2**0.67)*(x8**(-0.67)) +
        10.0 - x1 - x2
    )

def constraints_values(x: np.ndarray) -> np.ndarray:
    """
    Devuelve g(x) en forma g_i(x) <= 0.
    Si g_i(x) > 0, viola.
    """
    x1,x2,x3,x4,x5,x6,x7,x8 = x

    g1 = 0.0588*x5*x7 + 0.1*x1 - 1.0
    g2 = 0.0588*x6*x8 + 0.1*x1 + 0.1*x2 - 1.0

    g3 = 4.0*x3*(x5**(-1.0)) + 2.0*(x3**(-0.71))*(x5**(-1.0)) + 0.0588*(x3**(-1.3))*x7 - 1.0
    g4 = 4.0*x4*(x6**(-1.0)) + 2.0*(x4**(-0.71))*(x6**(-1.0)) + 0.0588*(x4**(-1.3))*x8 - 1.0

    return np.array([g1, g2, g3, g4], dtype=float)

def penalty(x: np.ndarray, lam: float = 1000.0) -> float:
    """
    Penalización cuadrática por violación de restricciones.
    F(x) = f(x) + lam * sum(max(0, g_i(x))^2)
    """
    g = constraints_values(x)
    viol = np.maximum(0.0, g)
    return lam * float(np.sum(viol**2))

def fitness(x: np.ndarray, lam: float = 1000.0) -> float:
    return float(objective(x) + penalty(x, lam=lam))

# ----------------------------
# PSO
# ----------------------------

def solve_pso(
    n_particles: int = 40,
    iters: int = 200,
    w: float = 0.72,
    c1: float = 1.49,
    c2: float = 1.49,
    lam: float = 1000.0,
    seed: int | None = None,
    x0: list[float] | None = None,
    bounds: list[tuple[float, float]] | None = None
) -> dict:
    """
    PSO con penalización y bounds.
    Retorna dict compatible con tu BD.
    """
    rng = np.random.default_rng(seed)

    if bounds is None:
        bounds = [(0.1, 10.0)] * 8

    dim = len(bounds)
    lb = np.array([b[0] for b in bounds], dtype=float)
    ub = np.array([b[1] for b in bounds], dtype=float)

    # Inicialización posiciones
    X = rng.uniform(lb, ub, size=(n_particles, dim))

    # Si nos pasan x0, lo metemos como una partícula (truco útil)
    if x0 is not None:
        x0_arr = np.array(x0, dtype=float)
        x0_arr = np.clip(x0_arr, lb, ub)
        X[0] = x0_arr

    # Velocidades iniciales (pequeñas)
    V = rng.uniform(-0.1, 0.1, size=(n_particles, dim)) * (ub - lb)

    # Bests
    pbest = X.copy()
    pbest_val = np.array([fitness(p, lam=lam) for p in pbest])

    gbest_idx = int(np.argmin(pbest_val))
    gbest = pbest[gbest_idx].copy()
    gbest_val = float(pbest_val[gbest_idx])

    # Para log / criterio de paro simple
    no_improve = 0
    best_history = []

    for t in range(iters):
        r1 = rng.random(size=(n_particles, dim))
        r2 = rng.random(size=(n_particles, dim))

        # Update velocidad y posición
        V = w * V + c1 * r1 * (pbest - X) + c2 * r2 * (gbest - X)
        X = X + V

        # Enforce bounds (clip)
        X = np.clip(X, lb, ub)

        # Evaluación
        vals = np.array([fitness(x, lam=lam) for x in X])

        # Actualiza pbest
        improved = vals < pbest_val
        pbest[improved] = X[improved]
        pbest_val[improved] = vals[improved]

        # Actualiza gbest
        new_gbest_idx = int(np.argmin(pbest_val))
        new_gbest_val = float(pbest_val[new_gbest_idx])

        if new_gbest_val + 1e-12 < gbest_val:
            gbest_val = new_gbest_val
            gbest = pbest[new_gbest_idx].copy()
            no_improve = 0
        else:
            no_improve += 1

        best_history.append(gbest_val)

        # Paro si ya no mejora (simple, práctico)
        if no_improve >= 40:
            break

    # Resultado final: reportamos f(x) real (sin penalización), y violaciones
    fx = float(objective(gbest))
    g = constraints_values(gbest)
    max_violation = float(np.max(g))

    success = (max_violation <= 1e-6)  # tolerancia
    message = (
        "OK (factible)" if success
        else f"No factible: max violación = {max_violation:.6g}"
    )

    return {
        "success": bool(success),
        "message": message,
        "iterations": int(len(best_history)),
        "fx": fx,
        "x": [float(v) for v in gbest],
        "max_constraint_violation": max_violation,
        # opcional por si luego quieres mostrar en UI:
        "g": [float(v) for v in g],
        "best_penalized": gbest_val
    }

def reference_solution() -> list[float]:
    # La del pizarrón
    return [6.4747, 2.2340, 0.6671, 0.5957, 5.9310, 5.5271, 1.0108, 0.4004]
