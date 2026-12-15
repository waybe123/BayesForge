import torch as t
import numpy as np
import time
from torch import nn, distributions as D
from scipy.stats import beta, gamma, norm
from scipy.special import betaln, gammaln
import matplotlib.pyplot as plt


def distribution(name: str, *args):
    if (
        name
        not in "Normal MultivariateNormal Bernoulli Beta Gamma Categorical Dirichlet".split()
    ):
        raise ValueError(name)
    return getattr(D, name)(
        *[t.as_tensor(a, dtype=t.float32) for a in args], validate_args=True
    )


def posterior(prior, likelihood, y):
    return lambda x: prior.log_prob(x) + likelihood(x).log_prob(y)


def logsumexp(x, dim=-1):
    return t.logsumexp(t.as_tensor(x, dtype=t.float), dim)


def infer(model="beta", a=1.0, b=1.0, total=10, observed=7):
    if b <= 0 or total <= 0:
        raise ValueError("invalid scale or exposure")
    if model == "beta":
        if a <= 0 or not 0 <= observed <= total:
            raise ValueError()
        p = beta(a + observed, b + total - observed)
        evidence = (
            betaln(a + observed, b + total - observed)
            - betaln(a, b)
            + gammaln(total + 1)
            - gammaln(observed + 1)
            - gammaln(total - observed + 1)
        )
    elif model == "gamma":
        if a <= 0 or observed < 0:
            raise ValueError()
        p = gamma(a + observed, scale=1 / (b + total))
        evidence = (
            gammaln(a + observed)
            - gammaln(a)
            + a * np.log(b)
            - (a + observed) * np.log(b + total)
            + observed * np.log(total)
            - gammaln(observed + 1)
        )
    elif model == "normal":
        v = 1 / (1 / b + total)
        p = norm(v * (a / b + observed), np.sqrt(v))
        evidence = norm.logpdf(observed, total * a, np.sqrt(total + total**2 * b))
    else:
        raise ValueError(model)
    return dict(
        mean=float(p.mean()),
        variance=float(p.var()),
        interval=p.ppf([0.025, 0.975]).tolist(),
        log_evidence=float(evidence),
    )


def linear(x, y, noise=0.2):
    cov = t.linalg.inv(t.eye(x.size(1), device=x.device) + x.T @ x / noise**2)
    return cov @ x.T @ y / noise**2, cov


def predictive(x, mean, cov, noise=0.2):
    return D.MultivariateNormal(
        x @ mean, x @ cov @ x.T + t.eye(len(x), device=x.device) * noise**2
    )


def gradient(fn, x):
    x = x.detach().requires_grad_()
    return t.autograd.grad(fn(x).sum(), x)[0]


def leapfrog(fn, x, p, step, n):
    p = p + step * gradient(fn, x) / 2
    for i in range(n):
        x = x + step * p
        p = p + step * gradient(fn, x) * (0.5 if i == n - 1 else 1)
    return x, -p


def chains(
    fn, x, method="mh", draws=1200, warmup=300, step=0.4, proposal=None, leaps=5
):
    start = time.perf_counter()
    samples = []
    errors = []
    accept = []
    for i in range(draws + warmup):
        if method == "hmc":
            p = t.randn_like(x)
            z, q = leapfrog(fn, x, p, step, leaps)
            ratio = ((p * p - q * q) / 2).sum(-1)
        elif method == "mh":
            z, ratio = (
                proposal(x, step) if proposal else (x + step * t.randn_like(x), 0.0)
            )
        else:
            raise ValueError(method)
        delta = fn(z) - fn(x) + ratio
        ok = delta > t.rand_like(delta).log()
        x = t.where(ok[:, None], z, x)
        if i < warmup:
            step *= np.exp(
                (ok.float().mean().item() - (0.8 if method == "hmc" else 0.35))
                / np.sqrt(i + 10)
            )
        else:
            samples.append(x)
            accept.append(ok)
            errors.append(-delta)
    err = t.stack(errors)
    return t.stack(samples, 1), dict(
        seconds=time.perf_counter() - start,
        acceptance=t.stack(accept).float().mean().item(),
        step=float(step),
        **(
            dict(
                divergences=int(((err.abs() > 1000) | ~err.isfinite()).sum()),
                energy_mae=float(err.abs().mean()),
            )
            if method == "hmc"
            else {}
        ),
    )


def gibbs(mean, cov, draws=1200, warmup=300):
    precision = t.linalg.inv(cov)
    x = t.randn(4, len(mean))
    result = []
    for i in range(draws + warmup):
        for j, row in enumerate(precision):
            x[:, j] += -(x - mean) @ row / row[j] + t.randn(4) / row[j].sqrt()
        if i >= warmup:
            result.append(x.clone())
    return t.stack(result, 1)


def diagnose(path="samples.npy"):
    x = np.load(path) if isinstance(path, str) else np.asarray(path)
    n = x.shape[1] // 2
    if n < 3:
        raise ValueError("too few samples")
    z = np.concatenate([x[:, :n], x[:, -n:]])
    w = z.var(1, ddof=1).mean(0)
    v = (1 - 1 / n) * w + z.mean(1).var(0, ddof=1)
    ac = autocorr(z)
    pairs = ac[1:-1:2] + ac[2::2]
    ess = len(z) * n / (1 + 2 * (pairs * np.cumprod(pairs > 0, 0)).sum(0))
    return dict(
        split_rhat=np.sqrt(v / w).tolist(),
        ess=ess.tolist(),
        mcse=np.sqrt(v / ess).tolist(),
    )


def autocorr(z):
    z = z - z.mean(1, keepdims=True)
    f = np.fft.rfft(z, n=2 * z.shape[1], axis=1)
    c = np.fft.irfft(abs(f) ** 2, axis=1).mean(0)[: z.shape[1]]
    return c / c[0]


def visualize(path="samples.npy"):
    z = np.load(path)
    fig, ax = plt.subplots(3, 1)
    ax[0].plot(z[:, :, 0].T)
    ax[1].hist(z[:, :, 0].flatten(), 40)
    ax[2].plot(autocorr(z)[:50])
    fig.tight_layout()
    fig.savefig("chains.png")
    plt.close(fig)


def sample(method="hmc", draws=1200, path="samples.npy"):
    z, info = chains(lambda x: -0.5 * x.square().sum(-1), t.randn(4, 2), method, draws)
    np.save(path, z.numpy())
    return info


def variational(fn, dim, steps=500, lr=0.03):
    mu = t.zeros(dim, requires_grad=True)
    log = t.zeros_like(mu, requires_grad=True)
    opt = t.optim.Adam([mu, log], lr)
    for _ in range(steps):
        q = D.Normal(mu, log.exp())
        z = q.rsample((128,))
        loss = (q.log_prob(z).sum(-1) - fn(z)).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    return mu.detach(), (2 * log.detach()).exp()


class BayesianMLP(nn.Module):
    def __init__(self, inputs=1, hidden=24, outputs=1):
        super().__init__()
        self.mu = nn.ParameterList(
            [
                nn.Parameter(t.randn(*s) * 0.3)
                for s in [(inputs, hidden), (hidden,), (hidden, outputs), (outputs,)]
            ]
        )
        self.logs = nn.ParameterList(
            [nn.Parameter(t.full_like(m, -3.0)) for m in self.mu]
        )

    def forward(self, x):
        a, b, c, d = [m + t.randn_like(m) * s.exp() for m, s in zip(self.mu, self.logs)]
        return (x @ a + b).tanh() @ c + d

    def objective(self, x, y, classification=False):
        kl = sum(
            D.kl_divergence(D.Normal(m, s.exp()), D.Normal(0.0, 1.0)).sum()
            for m, s in zip(self.mu, self.logs)
        )
        return kl + (
            nn.functional.cross_entropy(self(x), y, reduction="sum")
            if classification
            else -D.Normal(self(x), 0.15).log_prob(y).sum()
        )


def fit(steps=650):
    x = t.linspace(-2, 2, 160)[:, None]
    y = x.sin() + 0.15 * t.randn_like(x)
    test = t.arange(len(x)) % 4 == 0
    result = {}
    for name, m in [
        ("baseline", nn.Sequential(nn.Linear(1, 24), nn.Tanh(), nn.Linear(24, 1))),
        ("bayesian", BayesianMLP()),
    ]:
        opt = t.optim.Adam(m.parameters(), lr=0.015)
        for _ in range(steps):
            loss = (
                m.objective(x[~test], y[~test])
                if name == "bayesian"
                else (m(x[~test]) - y[~test]).square().mean()
            )
            opt.zero_grad()
            loss.backward()
            opt.step()
        with t.no_grad():
            z = t.stack([m(x[test]) for _ in range(256)])
            p = D.Normal(z.mean(0), (z.var(0) + 0.15**2).sqrt())
            e = y[test] - p.mean
            result[name] = dict(
                rmse=float(e.square().mean().sqrt()),
                nll=float(-p.log_prob(y[test]).mean()),
                coverage=float((e.abs() < 1.96 * p.stddev).float().mean()),
                predictive_mean_gap=float(e.mean()),
            )
    t.save(m.state_dict(), "bnn.pt")
    return result


@t.no_grad()
def predict(values):
    m = BayesianMLP()
    m.load_state_dict(t.load("bnn.pt", weights_only=True))
    x = t.tensor(values, dtype=t.float).reshape(-1, 1)
    z = t.stack([m(x) for _ in range(128)])
    return dict(mean=z.mean(0).tolist(), weight_std=z.std(0).tolist())


def compare():
    result = {}
    x = t.stack([t.ones(50), t.linspace(-1, 1, 50)], 1)
    y = x @ t.tensor([1.0, 2.0]) + 0.2 * t.randn(50)
    exact = infer()
    for name, (mu, cov) in [
        ("gaussian", (t.tensor([1.0, -2.0]), t.tensor([[1.0, 0.4], [0.4, 2.0]]))),
        ("linear", linear(x, y)),
        ("beta", (t.tensor([exact["mean"]]), t.tensor([[exact["variance"]]]))),
    ]:
        p = D.MultivariateNormal(mu, cov)
        fn = (
            p.log_prob
            if name != "beta"
            else lambda z: (
                8 * nn.functional.logsigmoid(z) + 4 * nn.functional.logsigmoid(-z)
            ).sum(-1)
        )
        if name == "linear":

            def fn(z):
                return -0.5 * (
                    z.square().sum(-1) + ((z @ x.T - y) / 0.2).square().sum(-1)
                )

        for method in ["mh", "hmc", "gibbs"] if name != "beta" else ["mh"]:
            start = time.perf_counter()
            if method == "gibbs":
                z = gibbs(mu, cov)
                info = dict(seconds=time.perf_counter() - start)
            else:
                z, info = chains(
                    fn,
                    t.randn(4, len(mu)),
                    method,
                    step=0.03 if name == "linear" else 0.4,
                )
            if name == "beta":
                z = z.sigmoid()
            if name == "gaussian" and method == "hmc":
                np.save("samples.npy", z.numpy())
                visualize()
            diag = diagnose(z.numpy())
            result[name + method] = dict(
                **info,
                **diag,
                min_ess_per_second=min(diag["ess"]) / info["seconds"],
                mean_mae=float((z.mean((0, 1)) - mu).abs().mean()),
                variance_mae=float((z.var((0, 1)) - cov.diag()).abs().mean()),
            )
        if name == "gaussian":
            a, b = variational(fn, 2)
            result["vi"] = dict(
                mean_mae=float((a - mu).abs().mean()),
                variance_mae=float((b - cov.diag()).abs().mean()),
            )
    return result


def benchmark():
    out = compare()
    out["regression"] = fit()
    for dev in ["cpu"] + (["cuda"] if t.cuda.is_available() else []):
        x = t.randn(4096, 32, device=dev)
        x.sum().item()
        start = time.perf_counter()
        for _ in range(80):
            z = t.logsumexp(x, -1)
        z.sum().item()
        out[dev + "_logsumexp_seconds"] = time.perf_counter() - start
    return out
