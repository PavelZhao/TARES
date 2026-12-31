"""Regression of the guarantee's scope; does not change the training update."""
import math
import unittest

try:
    import torch
except ImportError:
    torch = None


def dot(x, y):
    return math.fsum(a*b for a, b in zip(x, y))


def direction(h, m, v, step, *, beta1=0.9, beta2=0.999, eps=1e-8):
    """Real-arithmetic Adam direction from the same incoming state."""
    mt = [beta1*a + (1-beta1)*b for a, b in zip(m, h)]
    vt = [beta2*a + (1-beta2)*b*b for a, b in zip(v, h)]
    return [(a/(1-beta1**step))/(math.sqrt(b/(1-beta2**step))+eps)
            for a, b in zip(mt, vt)]


def example():
    g = [1.] + [.01]*200
    u = [.022] + [-.011]*200
    # Projection and norm cap from the released trainer:
    auxiliary = [x/.03 for x in u]
    coeff = min(dot(auxiliary, g), 0.) / dot(g, g)
    projected = [a-coeff*b for a, b in zip(auxiliary, g)]
    coefficient = min(.03, .25*math.sqrt(dot(g, g)) /
                      max(math.sqrt(dot(projected, projected)), 1e-12))
    return g, [coefficient*x for x in projected]


class OptimizerGuarantee(unittest.TestCase):
    def test_first_step_counterexample_respects_released_cap(self):
        g, u = example()
        h = [a+b for a, b in zip(g, u)]
        zero = [0.]*len(g)
        self.assertAlmostEqual(dot(g, u), 0.)
        self.assertLess(math.sqrt(dot(u, u)/dot(g, g)), .25)
        self.assertAlmostEqual(dot(g, h), dot(g, g))
        self.assertGreater(dot(g, direction(g, zero, zero, 1)), 2.99)
        self.assertLess(dot(g, direction(h, zero, zero, 1)), -.99)

    def test_momentum_counterexample(self):
        # m,v after gradient -2, before current positive gradient
        g, u = [1.], [.25]
        self.assertGreater(dot(g, u), 0.)
        self.assertLess(dot(g, direction([1.25], [-.2], [.004], 2)), 0.)

    @unittest.skipIf(torch is None, "requires PyTorch")
    def test_real_adam_first_step_reverses_baseline(self):
        g, u = example()
        g = torch.tensor(g, dtype=torch.float64)
        u = torch.tensor(u, dtype=torch.float64)
        zero = [0.]*len(g)
        eta = .001
        changes = []
        for h in (g, g+u):
            theta = torch.nn.Parameter(torch.zeros_like(g))
            opt = torch.optim.Adam([theta], lr=eta)
            theta.grad = h.clone()
            opt.step()
            predicted = torch.tensor(direction(h.tolist(), zero, zero, 1),
                                     dtype=torch.float64)
            torch.testing.assert_close(theta.detach(), -eta*predicted,
                                       rtol=1e-12, atol=1e-14)
            # f(theta)=g^T theta: the actual signed objective change.
            changes.append(float(g.dot(theta.detach())))
        self.assertLess(changes[0], 0.)
        self.assertGreater(changes[1], 0.)

    @unittest.skipIf(torch is None, "requires PyTorch")
    def test_real_adam_momentum_and_bias_correction(self):
        eta = .001
        p = torch.nn.Parameter(torch.zeros(1, dtype=torch.float64))
        opt = torch.optim.Adam([p], lr=eta)
        p.grad = torch.tensor([-2.], dtype=torch.float64)
        opt.step()
        before = p.detach().clone()
        m = opt.state[p]["exp_avg"].tolist()
        v = opt.state[p]["exp_avg_sq"].tolist()
        p.grad = torch.tensor([1.25], dtype=torch.float64)
        opt.step()
        delta = p.detach()-before
        expected = -eta*direction([1.25], m, v, 2)[0]
        self.assertAlmostEqual(float(delta.item()), expected, places=14)
        self.assertGreater(float(delta.item()), 0.)  # main gradient +1
