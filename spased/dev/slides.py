"""
slides.py -- moves of the whole scene along learned curved paths, one likelihood value each (development, 2026-12-24).

The slowest galaxy-wide values (a shared age, the level of a dust map) are slow because every pixel has to follow them. A slide moves one of them
and lets everything else follow at once, then accepts or rejects with the exact posterior. There is one slide per shared parameter and one per
map level; nothing is chosen by hand and nothing refers to a particular SFH.

**The path.** Every parameter is taken to its logit inside its prior box, so a path cannot leave the box, and standardised. A log mass is
replaced by the log light of its pixel (:func:`spased.dev.patch_light.patch_light` with single pixels), so a slide keeps every pixel's light. In
these coordinates, with u the shared values and x_i the map values of pixel i,

    du/de = c + C u,        dx_i/de = b + B x_i + D u,

the same few coefficients in every pixel. This is linear, so the flow for a step e is a matrix exponential: exactly invertible (step -e), with
ln |determinant| = e (tr C + n_pix tr B). A random walk in e with that factor in the acceptance leaves the posterior unchanged.

**What is learned.** One coefficient is fixed to 1 (the quantity the slide moves). The others minimise the scatter of the slope of ln P along the
path over states of the chain: each term of that slope has posterior mean zero (it is a divergence and vanishes at the walls), so what is left is
noise, and the path with the least noise is the one along which the posterior changes least. Linear least squares with 20-40 unknowns, whatever
the grid. The remaining noise s sets the step: at fixed other values the moved quantity can change by about 1 / s.

Learn from warmup or exploration states, then keep the slides fixed while sampling. They complement HMC, they do not replace it: patterns inside a
map that are not levels do not move.
"""
import contextlib

import jax
import jax.numpy as jnp
import numpy as np

from . import physical_kernel as pk
from .patch_light import patch_light

__all__ = ["Slides"]

_RIDGE = 1e-4            # relative to the terms' variances: only against exact collinearity
_WALK = 2.4              # step of a random walk on a Gaussian in its sd, one dimension (Gelman, Roberts & Gilks 1996)
_EDGE = 1e-7             # float32 guard: closest approach to a prior bound, in units of the box


class Slides:
    """``Slides(space, model, observations)``, then ``learn(theta)`` with states ``(n, ndim)`` at this ``beta``, then ``move(keys, theta, rounds)``.

    space : the sampler's space (``physical_space(target, ...)``)
    beta : the temperature the states and the moves belong to
    """

    def __init__(self, space, model, observations, beta=1.0):
        self.space, self.beta, layout, d = space, float(beta), model.layout, model.ndim
        index, shared, maps, names = np.arange(d), [], [], ([], [])
        for name in model.theta_index:
            i = index[model.theta_index[name]]
            i = i.reshape(layout.n_pix, -1) if name in layout.spatial_names else i.reshape(1, -1)
            for j in range(i.shape[1]):
                on_map = name in layout.spatial_names
                (maps if on_map else shared).append(i[:, j])
                names[on_map].append(name if i.shape[1] == 1 else f"{name}[{j}]")
        self.names, self.n_shared, self.n_maps, self.n_pix = names[0] + names[1], len(shared), len(maps), layout.n_pix
        self.shared, self.maps = np.concatenate(shared) if shared else np.zeros(0, int), np.stack(maps)
        light = patch_light(space, observations, model, model.components, 1)
        lo, hi = space["lo_w"], space["hi_w"]
        mass = np.zeros(d, bool)
        if light is not None:
            mass[light["idx"]] = True
            at, on = jnp.asarray(light["idx"], jnp.int32), jnp.ones(len(light["idx"]), lo.dtype)
        mass, scope = jnp.asarray(mass), contextlib.nullcontext if light is None else light["scope"]
        colour = (lambda w, sign: w) if light is None else (lambda w, sign: w.at[at].add(sign * light["g"](w, on)))

        def forward(w):
            y, room = colour(w, 1.0), _EDGE * (hi - lo)
            return jnp.where(mass, y, jnp.log(jnp.maximum(y - lo, room)) - jnp.log(jnp.maximum(hi - y, room)))

        def back(x):
            return colour(jnp.where(mass, x, lo + (hi - lo) * jax.nn.sigmoid(jnp.where(mass, 0.0, x))), -1.0)

        def log_density(x):
            with scope():
                w, z = back(x), jnp.where(mass, 0.0, x)
                inside = jnp.all(jnp.where(mass, (w > lo) & (w < hi), True))              # a log mass outside its box: rejected
                w = jnp.clip(w, lo, hi)
                th = jnp.clip(pk.to_theta(space, w), space["lo"], space["hi"])
                lp = space["log_q"](th) + self.beta * space["V"](th) + pk.log_jacobian(space, w)
                return jnp.where(inside, lp + jnp.sum(jnp.where(mass, 0.0, jax.nn.log_sigmoid(z) + jax.nn.log_sigmoid(-z))), -jnp.inf)
        self._forward, self._back, self._log_density = forward, back, log_density
        self._states = jax.jit(jax.vmap(lambda th: forward(pk.to_w(space, th))))
        self._slopes = jax.jit(jax.vmap(jax.grad(log_density)))

    def learn(self, theta, batch=16):
        """Fit every slide to the states ``theta``. Returns ``{name: (noise alone, noise with the rest following)}``, the scatter of the slope of ln P
        times the quantity's own sd, measured on states the fit has not seen: about 1 is ideal, and the square is roughly the number of HMC sweeps per
        independent draw that remains. Successive states of a chain are fine; more of them than coefficients are needed."""
        theta, a, m = np.asarray(theta, np.float32), self.n_shared, self.n_maps
        pad = -len(theta) % batch
        blocks = np.concatenate([theta, theta[:pad]]).reshape(-1, batch, theta.shape[1])
        x = [self._states(jnp.asarray(b)) for b in blocks]
        g = np.concatenate([np.asarray(self._slopes(b), np.float64) for b in x])[:len(theta)]
        x = np.concatenate([np.asarray(b, np.float64) for b in x])[:len(theta)]
        good = np.all(np.isfinite(g), axis=1)
        x, g = x[good], g[good]
        u, v, gu, gv = x[:, self.shared], x[:, self.maps], g[:, self.shared], g[:, self.maps]
        self.centre = np.r_[u.mean(0), v.mean((0, 2))]
        self.scale = np.maximum(np.r_[u.std(0), v.std((0, 2))], 1e-9)
        u, gu = (u - self.centre[:a]) / self.scale[:a], gu * self.scale[:a]
        v, gv = (v - self.centre[a:, None]) / self.scale[a:, None], gv * self.scale[a:, None]
        unknown = (a + m) * (1 + a + m) - a * m + 2                       # coefficients free to fit, with the slope's own trend
        if len(u) < 4 * unknown:
            raise ValueError(f"Slides.learn: {len(u)} usable states for {unknown} coefficients; give at least {4 * unknown}, better several times more")
        n, terms, place = len(u), [], []                             # every coefficient's part of the slope, and its place in the generator of (u, x_i, 1)
        for k in range(a):
            terms += [gu[:, k]] + [u[:, j] * gu[:, k] + (j == k) for j in range(a)]
            place += [(k, a + m)] + [(k, j) for j in range(a)]
        for k in range(m):
            total = gv[:, k].sum(1)
            terms += [total] + [u[:, j] * total for j in range(a)] + [(v[:, j] * gv[:, k]).sum(1) + self.n_pix * (j == k) for j in range(m)]
            place += [(a + k, a + m)] + [(a + k, j) for j in range(a)] + [(a + k, a + j) for j in range(m)]
        terms, level = np.stack(terms, 1), np.concatenate([u, v.mean(2)], 1)
        self.generator, self.trace, self.size, report = [], [], [], {}
        for s, name in enumerate(self.names):
            fixed = place.index((s, a + m))
            free = [j for j in range(len(place)) if j != fixed]
            sd = level[:, s].std()
            z = (level[:, s] - level[:, s].mean()) / sd
            trend = np.stack([np.ones(n), z, z ** 2], 1)              # the slope's own mean along the quantity is signal, not noise
            A, y = np.concatenate([terms[:, free], trend], 1), -terms[:, fixed]
            unit = np.r_[terms[:, free].std(0) + 1e-12, np.ones(3)]
            ridge = np.diag(np.r_[np.ones(len(free)), np.zeros(3)])

            def fit(rows):
                B = A[rows] / unit
                return np.linalg.solve(B.T @ B + _RIDGE * len(B) * ridge, B.T @ y[rows]) / unit
            beta, half = fit(np.arange(n)), np.arange(n) < n // 2
            noise = np.sqrt(np.mean(np.concatenate([(y - A @ fit(rows))[~rows] for rows in (half, ~half)]) ** 2))       # on states the fit has not seen
            L = np.zeros((a + m + 1, a + m + 1))
            L[place[fixed]] = 1.0
            for j, b in zip(free, beta):
                L[place[j]] = b
            self.generator.append(L)
            self.trace.append(np.trace(L[:a, :a]) + self.n_pix * np.trace(L[a:a + m, a:a + m]))
            self.size.append((min(1.0 / max(noise, 1e-9), sd), sd))
            report[name] = (float(terms[:, fixed].std() * sd), float(noise * sd))
        self._move = None
        return report

    def flow(self, x, s, step):
        """The state ``x`` (path coordinates) moved by ``step`` along slide ``s``."""
        a, m, f32 = self.n_shared, self.n_maps, lambda v: jnp.asarray(v, x.dtype)
        centre, scale, maps = f32(self.centre), f32(self.scale), jnp.asarray(self.maps)
        E = jax.scipy.linalg.expm(step * f32(np.stack(self.generator))[s])
        u, v = (x[self.shared] - centre[:a]) / scale[:a], (x[maps] - centre[a:, None]) / scale[a:, None]
        state = jnp.concatenate([jnp.broadcast_to(u[:, None], (a, v.shape[1])), v, jnp.ones((1, v.shape[1]), x.dtype)])
        new = jnp.matmul(E, state, precision=jax.lax.Precision.HIGHEST)
        return x.at[self.shared].set(new[:a, 0] * scale[:a] + centre[:a]).at[maps].set(new[a:a + m] * scale[a:, None] + centre[a:, None])

    def move(self, keys, theta, rounds):
        """``rounds`` times one slide of every quantity, in order, for chains ``theta`` ``(C, ndim)`` with a key each. Returns the states and the
        fraction accepted ``(C, number of slides)``. The step is a random walk whose size is drawn anew each time, log-uniformly between what the
        noise allows and the quantity's own spread: drawn without looking at the state, so the move is symmetric."""
        if self._move is None:
            sizes, trace, n = jnp.log(jnp.asarray(self.size, jnp.float32)), jnp.asarray(self.trace, jnp.float32), len(self.names)

            def slide(carry, item):
                (x, lp), (key, s) = carry, item
                k_size, k_step, k_accept = jax.random.split(key, 3)
                t = jax.random.uniform(k_size)
                step = _WALK * jnp.exp((1 - t) * sizes[s, 0] + t * sizes[s, 1]) * jax.random.normal(k_step)
                y = self.flow(x, s, step)
                lp_y = self._log_density(y)
                ratio = lp_y - lp + step * trace[s]
                take = jnp.isfinite(ratio) & (jnp.log(jax.random.uniform(k_accept)) < ratio)
                return (jnp.where(take, y, x), jnp.where(take, lp_y, lp)), take

            def chain(key, th, order):
                x = self._forward(pk.to_w(self.space, th))
                (x, _), take = jax.lax.scan(slide, (x, self._log_density(x)), (jax.random.split(key, len(order)), order))
                moved = jnp.clip(pk.to_theta(self.space, jnp.clip(self._back(x), self.space["lo_w"], self.space["hi_w"])), self.space["lo"], self.space["hi"])
                return jnp.where(jnp.any(take), moved, th), take.reshape(-1, n).mean(0)
            self._move = jax.jit(jax.vmap(chain, (0, 0, None)))
        return self._move(keys, theta, jnp.tile(jnp.arange(len(self.names)), rounds))
