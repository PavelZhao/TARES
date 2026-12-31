# Scope of the actor-gradient projection guarantee

This note states what the released optimizer actually guarantees. It does not
change the training algorithm, experiment presets, or reported results.
The trainer uses a single Adam optimizer over disjoint actor, critic and flow
parameters ([construction](tares_runner.py#L818-L828)), with PyTorch's standard
Adam defaults and a shared learning rate. Its actor gradient is the gradient of
a local loss with the sampled batch, latent variables, detached Q scale, flow
anchor and critic held fixed ([actor loss](tares_runner.py#L959-L971)).
The projection and cap operate on raw actor gradients
([projection](tares_runner.py#L1126-L1141)), before the Adam step
([update](tares_runner.py#L1143-L1150)).

## Raw gradient versus Adam step

Let $f(\theta)$ denote that fixed local actor objective, $g=\nabla f(\theta)$,
and $u$ the projected auxiliary gradient after applying the nonnegative
coefficient and norm cap. For the projected variant, in exact arithmetic,
$g^T u\geq0$, so $g^T(g+u)\geq\|g\|^2$. If $g\ne0$,
this makes $-(g+u)$ a strict first-order descent direction for $f$.
This statement concerns the raw gradient direction; it is not an Adam descent
guarantee. The no-projection ablation does not have this raw-gradient property.

Set $h=g+u$. For each actor coordinate, let $m_-,v_-$ be its Adam moments
before the update and $t$ its new step index (the indices may be different
across parameter tensors). With no weight decay, no AMSGrad and no gradient
clipping, the configuration used here, define

$$
m(h)=\beta_1m_-+(1-\beta_1)h,\qquad
v(h)=\beta_2v_-+(1-\beta_2)h^2,
$$
$$
d(h)=\frac{m(h)/(1-\beta_1^t)}
             {\sqrt{v(h)/(1-\beta_2^t)}+\varepsilon},
\qquad \theta^+=\theta-\eta d(h).
$$

Squares, divisions and roots are coordinatewise; $\eta>0$ is the learning
rate. This is the real-arithmetic Adam update, not a preconditioner fixed
independently of the auxiliary gradient.

Define $S(h)=g^T d(h)$. At a differentiable point, the derivative of
$f(\theta-a d(h))$ at $a=0$ is $-S(h)$.
Consequently **strict first-order descent holds if and only if $S(h)>0$**.
If $S(h)=0$, first-order information is inconclusive. In particular, an
acute angle between $g$ and $h$ is not sufficient and even the baseline
Adam step need not be a descent direction.

If $\nabla f$ is $L$-Lipschitz on the candidate step segment, the
descent lemma gives

$$
f(\theta-\eta d(h))\le f(\theta)-\eta S(h)
                       +\frac{L\eta^2}{2}\|d(h)\|^2.
$$

Thus $S(h)>0$ and $0<\eta<2S(h)/(L\|d(h)\|^2)$ suffice for
strict finite-step decrease when $L>0$. For $L=0$, a positive
$S(h)$ already suffices along the segment. These are conditional statements:
the released implementation does not enforce an Adam-alignment test, estimate
this local Lipschitz constant, or do a line search. Nonsmooth points of a
ReLU/clamp network require separate treatment; no smoothness assumption is
claimed there.

## Comparison with the auxiliary-off step

Use the same pre-step actor parameters, Adam moments, step counters, batch and
frozen objective for both candidates. Let $d_0=d(g)$, computed with its own
updated first and second moments from that same incoming state, and
$d_1=d(g+u)$. Define $\Delta=S(g+u)-S(g)$. Then

$$
 f(\theta-\eta d_1)-f(\theta-\eta d_0)
       =-\eta\Delta+o(\eta).
$$

Strict first-order improvement relative to that counterfactual baseline holds
if and only if $\Delta>0$. With a common $L$-Lipschitz gradient bound on
both step segments, a sufficient condition for strict finite-step improvement
is

$$
 \Delta>\frac{L\eta}{2}(\|d_1\|^2+\|d_0\|^2).
$$

Indeed, apply both the upper and lower Taylor remainder bounds at
$\theta$, subtract them, and use the displayed inequality. Absolute
descent and relative improvement are distinct conditions. This comparison is
not a guarantee about separately trained policies with different Adam
histories or about a changing critic, changing data, population return or
long-run convergence.

## Counterexamples under the released cap

At the first step (zero incoming moments), Adam has
$d_i(h)=h_i/(|h_i|+\varepsilon)$.
For $g=(1,0.01,\dots,0.01)$ with 200 small coordinates, take
$u=(0.022,-0.011,\dots,-0.011)$. Then $g^Tu=0$ and
$\|u\|/\|g\|<0.25$, so the perturbation is allowed by the released
norm cap and can be obtained with coefficient 0.03 and auxiliary gradient
$u/0.03$. For $\varepsilon=10^{-8}$, the baseline alignment
$g^Td(g)$ is approximately $3$ but the perturbed alignment is
approximately $-1$. The main objective can therefore increase even at the
first Adam step despite the raw gradient certificate.

Momentum is another independent obstruction. In one dimension, start from
zero Adam state, process a gradient $-2$, and then take current main
gradient $g=1$ and auxiliary contribution $u=0.25$. With
$\beta_1=0.9$, the second-step first moment is $-0.055$, so the
bias-corrected Adam direction has negative alignment with $g$ even though
$g u>0$. The denominator and bias corrections are strictly positive and
cannot change that sign.

The reproducible tests in `test_optimizer_guarantee.py` include the actual
PyTorch Adam updates and their real-arithmetic predictions. Run them with
`python -m unittest -v test_optimizer_guarantee` in the PyTorch environment.
