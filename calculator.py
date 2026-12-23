import math
import numpy as np
from scipy import stats


def _f(v, d=0.0):
    try:
        x = float(v)
        return d if (math.isnan(x) or math.isinf(x)) else x
    except Exception:
        return d


def _i(v, d=0):
    try:
        return int(round(float(v)))
    except Exception:
        return d


def _arr(a, nd=6):
    return [0.0 if (math.isnan(float(x)) or math.isinf(float(x))) else round(float(x), nd) for x in a]


def calculate_distribution(dist_type: str, params: dict, sim_n: int = 1000, seed: int = 42):
    dist_type = (dist_type or "hypergeometric").lower().strip()
    sim_n = max(50, min(5000, _i(sim_n, 1000)))
    rng = np.random.default_rng(_i(seed, 42))

    if dist_type == "binomial":
        n = max(1, _i(params.get("n", 10), 10))
        p = max(0.001, min(0.999, _f(params.get("p", 0.5), 0.5)))
        k = max(0, min(n, _i(params.get("k", 2), 2)))
        rv = stats.binom(n, p)
        xs = np.arange(0, n + 1)
        ys = rv.pmf(xs)
        point_prob, cdf_val, mean, var = float(rv.pmf(k)), float(rv.cdf(k)), float(rv.mean()), float(rv.var())
        samples = rv.rvs(size=sim_n, random_state=rng).tolist()
        meta = {"dist_type": dist_type, "name": "Binomial", "category": "Diskrit", "label_y": "P(X = k)"}
        formula = r"P(X = k) = \binom{n}{k} p^k (1-p)^{n-k}"
        steps = [f"n={n}, p={p}, k={k}", f"P(X={k})={point_prob:.6f}, CDF={cdf_val:.6f}", f"μ={mean:.4f}, Var={var:.4f}"]
    elif dist_type == "geometric":
        p = max(0.01, min(0.99, _f(params.get("p", 0.3), 0.3)))
        k = max(1, _i(params.get("k", 3), 3))
        rv = stats.geom(p)
        xs = np.arange(1, max(k + 8, 15))
        ys = rv.pmf(xs)
        point_prob, cdf_val, mean, var = float(rv.pmf(k)), float(rv.cdf(k)), float(rv.mean()), float(rv.var())
        samples = rv.rvs(size=sim_n, random_state=rng).tolist()
        meta = {"dist_type": dist_type, "name": "Geometrik", "category": "Diskrit", "label_y": "P(X = k)"}
        formula = r"P(X = k) = (1-p)^{k-1} p"
        steps = [f"p={p}, k={k}", f"P(X={k})={point_prob:.6f}, CDF={cdf_val:.6f}", f"μ={mean:.4f}, Var={var:.4f}"]
    elif dist_type == "poisson":
        lam = max(0.1, _f(params.get("lambda", 4.0), 4.0))
        k = max(0, _i(params.get("k", 5), 5))
        rv = stats.poisson(lam)
        xs = np.arange(0, max(k + 8, int(lam + 4 * math.sqrt(lam)) + 1))
        ys = rv.pmf(xs)
        point_prob, cdf_val, mean, var = float(rv.pmf(k)), float(rv.cdf(k)), float(rv.mean()), float(rv.var())
        samples = rv.rvs(size=sim_n, random_state=rng).tolist()
        meta = {"dist_type": dist_type, "name": "Poisson", "category": "Diskrit", "label_y": "P(X = k)"}
        formula = r"P(X = k) = \frac{\lambda^k e^{-\lambda}}{k!}"
        steps = [f"λ={lam}, k={k}", f"P(X={k})={point_prob:.6f}, CDF={cdf_val:.6f}", f"μ={mean:.4f}, Var={var:.4f}"]
    elif dist_type == "normal":
        mu = _f(params.get("mu", 0.0), 0.0)
        sigma = max(0.05, _f(params.get("sigma", 1.0), 1.0))
        x_val = _f(params.get("x", mu + sigma), mu + sigma)
        rv = stats.norm(loc=mu, scale=sigma)
        xs = np.linspace(mu - 4 * sigma, mu + 4 * sigma, 120)
        ys = rv.pdf(xs)
        point_prob, cdf_val, mean, var = float(rv.pdf(x_val)), float(rv.cdf(x_val)), mu, sigma ** 2
        samples = rv.rvs(size=sim_n, random_state=rng).tolist()
        meta = {"dist_type": "normal", "name": "Normal", "category": "Kontinu", "label_y": "f(x)"}
        formula = r"f(x) = \frac{1}{\sigma\sqrt{2\pi}} \exp\!\left(-\frac{(x-\mu)^2}{2\sigma^2}\right)"
        steps = [f"μ={mu}, σ={sigma}, x={x_val}", f"f(x)={point_prob:.6f}, CDF={cdf_val:.6f}", f"μ={mean:.4f}, Var={var:.4f}"]
    elif dist_type == "uniform":
        a = _f(params.get("a", 0.0), 0.0)
        b = max(a + 0.5, _f(params.get("b", 10.0), 10.0))
        x_val = _f(params.get("x", (a + b) / 2), (a + b) / 2)
        rv = stats.uniform(loc=a, scale=b - a)
        xs = np.linspace(a - 0.1 * (b - a), b + 0.1 * (b - a), 120)
        ys = rv.pdf(xs)
        point_prob, cdf_val, mean, var = float(rv.pdf(x_val)), float(rv.cdf(x_val)), float(rv.mean()), float(rv.var())
        samples = rv.rvs(size=sim_n, random_state=rng).tolist()
        meta = {"dist_type": dist_type, "name": "Uniform", "category": "Kontinu", "label_y": "f(x)"}
        formula = r"f(x) = \frac{1}{b-a}"
        steps = [f"a={a}, b={b}, x={x_val}", f"f(x)={point_prob:.6f}, CDF={cdf_val:.6f}", f"μ={mean:.4f}, Var={var:.4f}"]
    elif dist_type == "gamma":
        alpha = max(0.2, _f(params.get("alpha", 2.0), 2.0))
        beta = max(0.1, _f(params.get("beta", 2.0), 2.0))
        x_val = max(0.01, _f(params.get("x", 3.0), 3.0))
        rv = stats.gamma(a=alpha, scale=beta)
        xs = np.linspace(0.01, max(x_val * 1.5, alpha * beta + 4 * math.sqrt(alpha) * beta), 120)
        ys = rv.pdf(xs)
        point_prob, cdf_val, mean, var = float(rv.pdf(x_val)), float(rv.cdf(x_val)), float(rv.mean()), float(rv.var())
        samples = rv.rvs(size=sim_n, random_state=rng).tolist()
        meta = {"dist_type": dist_type, "name": "Gamma", "category": "Kontinu", "label_y": "f(x)"}
        formula = r"f(x) = \frac{x^{\alpha-1} e^{-x/\beta}}{\beta^{\alpha}\Gamma(\alpha)}"
        steps = [f"α={alpha}, β={beta}, x={x_val}", f"f(x)={point_prob:.6f}, CDF={cdf_val:.6f}", f"μ={mean:.4f}, Var={var:.4f}"]
    elif dist_type == "beta":
        alpha = max(0.2, _f(params.get("alpha", 2.0), 2.0))
        beta = max(0.2, _f(params.get("beta", 5.0), 5.0))
        x_val = max(0.01, min(0.99, _f(params.get("x", 0.3), 0.3)))
        rv = stats.beta(a=alpha, b=beta)
        xs = np.linspace(0.01, 0.99, 120)
        ys = rv.pdf(xs)
        point_prob, cdf_val, mean, var = float(rv.pdf(x_val)), float(rv.cdf(x_val)), float(rv.mean()), float(rv.var())
        samples = rv.rvs(size=sim_n, random_state=rng).tolist()
        meta = {"dist_type": dist_type, "name": "Beta", "category": "Kontinu", "label_y": "f(x)"}
        formula = r"f(x) = \frac{x^{\alpha-1}(1-x)^{\beta-1}}{B(\alpha, \beta)}"
        steps = [f"α={alpha}, β={beta}, x={x_val}", f"f(x)={point_prob:.6f}, CDF={cdf_val:.6f}", f"μ={mean:.4f}, Var={var:.4f}"]
    else:
        N = max(2, _i(params.get("N", 50), 50))
        K = max(1, min(N, _i(params.get("K", 20), 20)))
        n = max(1, min(N, _i(params.get("n", 10), 10)))
        k = max(0, min(n, _i(params.get("k", 4), 4)))
        rv = stats.hypergeom(N, K, n)
        xs = np.arange(max(0, n - (N - K)), min(n, K) + 1)
        ys = rv.pmf(xs)
        point_prob, cdf_val, mean, var = float(rv.pmf(k)), float(rv.cdf(k)), float(rv.mean()), float(rv.var())
        samples = rv.rvs(size=sim_n, random_state=rng).tolist()
        meta = {"dist_type": "hypergeometric", "name": "Hipergeometrik", "category": "Diskrit", "label_y": "P(X = k)"}
        formula = r"P(X = k) = \frac{\binom{K}{k}\binom{N-K}{n-k}}{\binom{N}{n}}"
        steps = [f"N={N}, K={K}, n={n}, k={k}", f"P(X={k})={point_prob:.6f}, CDF={cdf_val:.6f}", f"μ={mean:.4f}, Var={var:.4f}"]

    sim_arr = np.array(samples, dtype=float)
    chunks = np.array_split(sim_arr, 10)
    batches = []
    if meta["category"] == "Diskrit":
        bins = xs.tolist()
        labels = [str(int(b)) for b in bins]
        cum = np.array([], dtype=float)
        for idx, ch in enumerate(chunks, 1):
            cum = np.concatenate([cum, ch])
            batches.append({"step": idx, "n_done": int(len(cum)), "sim_mean": round(float(np.mean(cum)), 4), "counts": [int(np.sum(cum == b)) for b in bins]})
    else:
        hist_counts, edges = np.histogram(sim_arr, bins=18)
        labels = [f"{edges[i]:.2f}" for i in range(len(hist_counts))]
        cum = np.array([], dtype=float)
        for idx, ch in enumerate(chunks, 1):
            cum = np.concatenate([cum, ch])
            c_counts, _ = np.histogram(cum, bins=edges)
            batches.append({"step": idx, "n_done": int(len(cum)), "sim_mean": round(float(np.mean(cum)), 4), "counts": c_counts.tolist()})

    return {
        "meta": meta,
        "params": params,
        "formula_latex": formula,
        "summary": {
            "point_prob": round(point_prob, 6),
            "cdf": round(cdf_val, 6),
            "mean": round(mean, 4),
            "variance": round(var, 4),
            "sim_mean": round(float(np.mean(sim_arr)), 4),
            "sim_n": sim_n,
        },
        "chart": {"x": _arr(xs, 3), "y": _arr(ys, 6)},
        "steps": steps,
        "simulation": {"labels": labels, "batches": batches},
    }
