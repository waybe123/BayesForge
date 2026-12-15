from bayesforge.api import (
    infer,
    distribution,
    leapfrog,
    chains,
    diagnose,
    BayesianMLP,
    linear,
    gibbs,
)
import torch as t
import pytest


def test_exact():
    assert infer()["mean"] == pytest.approx(8 / 12)
    assert infer("normal", 0, 1, 1, 2)["mean"] == 1
    assert infer("gamma", 1, 1, 1, 3)["mean"] == 2
    with pytest.raises(ValueError):
        distribution("Normal", 0, -1)


def test_reverse():
    def fn(z):
        return -z.square().sum(-1) / 2

    x = t.ones(4, 2)
    p = t.randn_like(x)
    a, b = leapfrog(fn, x, p, 0.1, 6)
    assert t.allclose(leapfrog(fn, a, b, 0.1, 6)[0], x, atol=1e-5)


def test_sampling():
    t.manual_seed(7)
    z, _ = chains(lambda x: -x.square().sum(-1) / 2, t.randn(4, 1), draws=600)
    assert abs(z.mean()) < 0.2
    assert diagnose(z.numpy())["split_rhat"][0] < 1.1


def test_linear():
    m, c = linear(t.ones(1, 1), t.ones(1), 1)
    assert abs(gibbs(m, c).mean() - 0.5) < 0.08


def test_classifier():
    m = BayesianMLP(outputs=2)
    m.objective(t.ones(5, 1), t.zeros(5, dtype=t.long), True).backward()
    assert m.logs[0].grad is not None
