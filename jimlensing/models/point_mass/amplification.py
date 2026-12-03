"""
Routines for computing the gamma function and the confluent hypergeometric function 
"""

import os
from functools import partial

import jax
import jax.numpy as jnp
from jax import lax

import numpy as np
from ...interpolation.interpolation import basis

_x64_flag = os.environ.get("JIMLENSING_USE_X64", os.environ.get("JAX_ENABLE_X64", "1"))
USE_X64 = _x64_flag.lower() in ("1", "true", "yes", "on")

if USE_X64:
    jax.config.update("jax_enable_x64", True)
    REAL, CPLX = jnp.float64, jnp.complex128
else:
    REAL, CPLX = jnp.float32, jnp.complex64

INT = jnp.int32

PI = jnp.asarray(jnp.pi, dtype=REAL)
MSUN_SEC = jnp.asarray(4.9254909476412675e-06, dtype=REAL)
ONE_C = jnp.asarray(1.0, dtype=CPLX)

U_MIN = REAL(1e-12 if USE_X64 else 1e-7)
X_MIN = REAL(1e-300 if USE_X64 else 1e-30)
Y_MIN = REAL(1e-8)

U_TEMME = REAL(4.0)
ZETA_SERIES = REAL(5.0)
ZETA_ASYMPTOTIC = REAL(22.0)

SERIES_MAX_TERMS = 256 if USE_X64 else 192
SERIES_B_MAX_TERMS = 900 if USE_X64 else 640
RECURRENCE_MAX_STEPS = 96
ASYMPTOTIC_TERMS = 17
BESSEL_SERIES_TERMS = 80
BESSEL_SWITCH_X = REAL(20.0)


def _real(x):
    return jnp.asarray(x, dtype=REAL)


def _cplx(x):
    return jnp.asarray(x, dtype=CPLX)


# Log-gamma (Lanczos, g = 7, n = 9)
LANCZOS_G = REAL(7.0)
LANCZOS_COEFFS = jnp.asarray([
    0.99999999999980993,
    676.5203681218851,
    -1259.1392167224028,
    771.32342877765313,
    -176.61502916214059,
    12.507343278686905,
    -0.13857109526572012,
    9.9843695780195716e-6,
    1.5056327351493116e-7,
], dtype=CPLX)
LOG_SQRT_2PI = _cplx(jnp.log(jnp.sqrt(REAL(2.0) * PI)))
LOG_PI = _cplx(jnp.log(PI))


def _loggamma_lanczos(z):
    """
    Lanczos approximation, valid for Re(z) >= 0.5.

    Parameters
    ----------
    z : complex
        Argument.

    Returns
    -------
    complex
        log Gamma(z).
    """
    z_minus_1 = z - 1.0
    k = jnp.arange(1, LANCZOS_COEFFS.shape[0], dtype=INT).astype(CPLX)
    series = LANCZOS_COEFFS[0] + jnp.sum(LANCZOS_COEFFS[1:] / (z_minus_1 + k))
    t = z_minus_1 + _cplx(LANCZOS_G + 0.5)
    return LOG_SQRT_2PI + (z_minus_1 + 0.5) * jnp.log(t) - t + jnp.log(series)


@jax.checkpoint
def loggamma(z):
    """
    log Gamma(z), using the reflection formula for Re(z) < 0.5.

    Parameters
    ----------
    z : complex
        Argument.

    Returns
    -------
    complex
        log Gamma(z).
    """
    z = _cplx(z)
    return lax.cond(
        jnp.real(z) < 0.5,
        lambda z: LOG_PI - jnp.log(jnp.sin(_cplx(PI) * z)) - _loggamma_lanczos(1.0 - z),
        _loggamma_lanczos,
        z,
    )


# 1F1: power series
@partial(jax.checkpoint, static_argnums=(4,))
def _hyp1f1_power_series(u, y2, b, n_terms, max_terms):
    """
    Sum the first n_terms terms (at least 20, at most max_terms).
    Term n is obtained from term n - 1 by multiplying with the ratio
        (-u*zeta + i*(n - 1)*zeta) / (n*(n + b - 1)).

    Parameters
    ----------
    u : float
        Half the dimensionless frequency, u = w/2.
    y2 : float
        Square of the source position, y^2.
    b : int
        Second parameter of 1F1.
    n_terms : int
        Number of terms to sum.
    max_terms : int
        Maximum number of terms; fixes the loop length.

    Returns
    -------
    complex
        1F1(i*u; b; i*zeta), with zeta = u*y2.
    """
    n_terms = jnp.minimum(jnp.maximum(n_terms, INT(20)), INT(max_terms))
    b = jnp.asarray(b, dtype=INT).astype(REAL)
    zeta = y2 * u
 
    def step(carry, n):
        term, total = carry
        n_real = n.astype(REAL)
        n_minus_1 = (n - 1).astype(REAL)
        denom = (n_minus_1 + b) * n_real
 
        ratio = lax.complex(-(zeta * u) / denom, (n_minus_1 * zeta) / denom)
        new_term = ratio * term
 
        active = n < n_terms
        term = jnp.where(active, new_term, term)
        total = jnp.where(active, total + new_term, total)
        return (term, total), None
 
    (_, total), _ = lax.scan(step, (ONE_C, ONE_C), jnp.arange(1, max_terms, dtype=INT))
    return total



def hyp1f1_series(u, y2):
    """
    1F1(i*u; 1; i*zeta) by direct summation, for u <= 4 and zeta < 5.

    Parameters
    ----------
    u : float
        Half the dimensionless frequency, u = w/2.
    y2 : float
        Square of the source position, y^2.

    Returns
    -------
    complex
        1F1(i*u; 1; i*zeta), with zeta = u*y2.
    """
    n_terms = (10.0 * jnp.abs(y2 * u * u)).astype(INT)
    return _hyp1f1_power_series(u, y2, INT(1), n_terms, SERIES_MAX_TERMS)


# 1F1: downwards recurrence
@jax.checkpoint
def hyp1f1_recurrence(u, y2):
    """
    1F1(i*u; 1; i*zeta) for u <= 4 and 5 <= zeta <= 22.

    Starts from power series at b = b_start + 1 and b_start + 2, with
    b_start = 22 * floor(zeta / 5), and recurses down to b = 1.

    Parameters
    ----------
    u : float
        Half the dimensionless frequency, u = w/2.
    y2 : float
        Square of the source position, y^2.

    Returns
    -------
    complex
        1F1(i*u; 1; i*zeta), with zeta = u*y2.
    """
    zeta = y2 * u
    b_start = (22.0 * jnp.floor(zeta / ZETA_SERIES)).astype(INT)
    n_terms = 10 * jnp.abs(u * u * y2).astype(INT)

    f_b2 = _hyp1f1_power_series(u, y2, b_start + 2, n_terms, SERIES_B_MAX_TERMS)
    f_b1 = _hyp1f1_power_series(u, y2, b_start + 1, n_terms, SERIES_B_MAX_TERMS)

    def step(carry, i):
        f_b2, f_b1 = carry
        b = b_start - i
        ratio = 1j * _cplx(zeta / b.astype(REAL))
        damping = 1.0 - 1j * u / (b + 1).astype(REAL)
        f_b = (1.0 + ratio) * f_b1 - damping * ratio * f_b2

        active = i < b_start
        return (jnp.where(active, f_b1, f_b2), jnp.where(active, f_b, f_b1)), None

    (_, f_1), _ = lax.scan(step, (f_b2, f_b1), jnp.arange(RECURRENCE_MAX_STEPS, dtype=INT))
    return f_1


# 1F1: large-zeta asymptotic expansion
@jax.checkpoint
def hyp1f1_asymptotic(u, y2):
    """
    1F1(i*u; 1; i*zeta) for u <= 4 and zeta > 22.

    The result is the sum of two asymptotic series in 1/z, with a = i*u and z = i*zeta.

    Parameters
    ----------
    u : float
        Half the dimensionless frequency, u = w/2.
    y2 : float
        Square of the source position, y^2.

    Returns
    -------
    complex
        1F1(i*u; 1; i*zeta), with zeta = u*y2.
    """
    zeta = y2 * u
    a = _cplx(1j * u)
    z = _cplx(1j * zeta)

    def step(carry, k):
        term_1, sum_1, term_2, sum_2 = carry
        k_real = k.astype(REAL)
        denom = _cplx(k_real + 1.0) * z

        t1 = 1.0 - a + k_real
        term_1 = term_1 * ((t1 * t1) / denom)

        t2 = a + k_real
        term_2 = term_2 * (-(t2 * t2) / denom)

        return (term_1, sum_1 + term_1, term_2, sum_2 + term_2), None

    init = (ONE_C, ONE_C, ONE_C, ONE_C)
    (_, sum_1, _, sum_2), _ = lax.scan(step, init, jnp.arange(ASYMPTOTIC_TERMS, dtype=INT))

    part_1 = jnp.exp(z) * jnp.power(z, a - 1.0) * sum_1 * jnp.exp(-loggamma(a))
    part_2 = jnp.exp(_cplx(1j * PI) * a) * jnp.power(z, -a) * sum_2 * jnp.exp(-loggamma(1.0 - a))
    return part_1 + part_2


# 1F1: Temme's Bessel expansion
def _bessel_series(x, order):
    """
    Taylor series of J_order(x) for order 0 or 1.

    Parameters
    ----------
    x : float
        Argument.
    order : int
        Order of the Bessel function, 0 or 1.

    Returns
    -------
    float
        J_order(x).
    """
    quarter_x2 = 0.25 * x * x
    order_real = REAL(order)

    def step(k, carry):
        term, total = carry
        k_real = (k + 1).astype(REAL)
        term = term * (-quarter_x2) / (k_real * (k_real + order_real))
        return term, total + term

    first_term = jnp.ones_like(x, dtype=REAL) if order == 0 else 0.5 * x
    _, total = lax.fori_loop(0, BESSEL_SERIES_TERMS, step, (first_term, first_term))
    return total


def _bessel_j0_j1_asymptotic(x):
    """
    Large-x expansions of J0 and J1 up to 1/x^2.

    Parameters
    ----------
    x : float
        Argument.

    Returns
    -------
    j0, j1 : float
        J0(x) and J1(x).
    """
    x = jnp.maximum(x, X_MIN)
    amplitude = jnp.sqrt(2.0 / (PI * x))

    phase_0 = x - PI / 4.0
    j0 = amplitude * (
        jnp.cos(phase_0)
        + (1.0 / (8.0 * x)) * jnp.sin(phase_0)
        - (9.0 / (128.0 * x * x)) * jnp.cos(phase_0)
    )

    phase_1 = x - 3.0 * PI / 4.0
    j1 = amplitude * (
        jnp.cos(phase_1)
        - (3.0 / (8.0 * x)) * jnp.sin(phase_1)
        + (15.0 / (128.0 * x * x)) * jnp.cos(phase_1)
    )
    return j0, j1


@jax.checkpoint
def hyp1f1_temme(u, y2):
    """
    1F1(i*u; 1; i*zeta) for u > 4.

    Parameters
    ----------
    u : float
        Half the dimensionless frequency, u = w/2.
    y2 : float
        Square of the source position, y^2.

    Returns
    -------
    complex
        1F1(i*u; 1; i*zeta), with zeta = u*y2.
    """
    eta = 2.0 * jnp.log(0.5 * jnp.sqrt(y2) + jnp.sqrt(1.0 + 0.25 * y2))
    sinh_eta = jnp.sinh(eta)
    sinh_half_eta = jnp.sinh(eta / 2.0)
    cosh_eta = jnp.cosh(eta)
    coth_half_eta = 1.0 / jnp.tanh(eta / 2.0)
    exp_eta = jnp.exp(eta)
    exp_minus_eta = jnp.exp(-eta)

    beta = 0.5 * (eta + sinh_eta)
    sqrt_beta = jnp.sqrt(beta)

    xi2 = 0.5 * coth_half_eta
    xi3 = -0.25 * (2.0 + cosh_eta) / (sinh_half_eta**2)
    xi4 = 0.25 * (5.0 + cosh_eta) * coth_half_eta / (sinh_half_eta**2)
    sqrt_xi2 = jnp.sqrt(xi2)

    alpha0 = sqrt_beta / sqrt_xi2
    alpha1 = -xi3 * sqrt_beta / (3.0 * sqrt_xi2 * xi2)
    alpha2 = (
        9.0 * xi2**3 - 9.0 * xi2 * xi4 * beta + 11.0 * beta * xi3**2
    ) / (36.0 * sqrt_beta * sqrt_xi2 * xi2**2)

    inv = 1.0 / (1.0 - exp_minus_eta)
    f0_plus = inv * alpha0
    f1_plus = inv * (alpha1 - exp_minus_eta * f0_plus)
    f2_plus = inv * (alpha2 + exp_minus_eta * (f0_plus - 2.0 * f1_plus))

    inv = 1.0 / (1.0 - exp_eta)
    f0_minus = -inv * alpha0
    f1_minus = inv * (alpha1 - exp_eta * f0_minus)
    f2_minus = inv * (-alpha2 + exp_eta * (f0_minus - 2.0 * f1_minus))

    gamma1 = xi3 / (6.0 * xi2)
    t01 = sqrt_beta * sqrt_xi2
    t02 = xi2 + sqrt_beta * xi3 / (3.0 * sqrt_xi2)

    a0 = 0.5 * (f0_plus + f0_minus)
    b0 = 0.5 * (f0_plus - f0_minus) / beta

    scale = alpha0 / (8.0 * sqrt_beta * sqrt_xi2)
    a1 = scale * (
        f2_plus - f2_minus - 2.0 * b0 * t02
        - 2.0 * gamma1 * (f1_plus + f1_minus - 2.0 * b0 * t01)
    )
    b1 = scale * (f2_plus + f2_minus - 2.0 * gamma1 * (f1_plus - f1_minus)) / beta

    j0, j1 = lax.cond(
        2.0 * u * beta < BESSEL_SWITCH_X,
        lambda x: (_bessel_series(x, 0), _bessel_series(x, 1)),
        _bessel_j0_j1_asymptotic,
        2.0 * u * beta,
    )

    a_sum = _cplx(a0) - 1j * _cplx(a1) / _cplx(u)
    b_sum = _cplx(b0) - 1j * _cplx(b1) / _cplx(u)
    phase = jnp.exp(_cplx(0.5j * u * y2))
    return phase * (_cplx(j0) * a_sum - 1j * _cplx(beta * j1) * b_sum)


# 1F1: branch selection
@jax.checkpoint
def hyp1f1(u, y2):
    """
    u > 4                   -> Temme expansion
    u <= 4, zeta > 22       -> large-zeta asymptotic expansion
    u <= 4, zeta < 5        -> power series
    u <= 4, 5 <= zeta <= 22 -> backward recurrence

    Parameters
    ----------
    u : float
        Half the dimensionless frequency, u = w/2.
    y2 : float
        Square of the source position, y^2.

    Returns
    -------
    complex
        1F1(i*u; 1; i*zeta), with zeta = u*y2.
    """
    u, y2 = _real(u), _real(y2)
    zeta = u * y2
    branch = jnp.select(
        [u > U_TEMME, zeta > ZETA_ASYMPTOTIC, zeta < ZETA_SERIES],
        [INT(0), INT(1), INT(2)],
        default=INT(3),
    )
    return lax.switch(
        branch,
        [hyp1f1_temme, hyp1f1_asymptotic, hyp1f1_series, hyp1f1_recurrence],
        u,
        y2,
    )


# Amplification factor
@jax.checkpoint
def amplification(u, y):
    """
    Returns the amplfication factor of a
    point mass lens at dimensionless frequency w = 2*u.

    Parameters
    ----------
    u : float
        Half the dimensionless frequency, u = w/2.
    y : float
        Dimensionless source position.

    Returns
    -------
    complex
        Amplification factor F(u, y).
    """
    y = jnp.maximum(y, Y_MIN)
    x_min = 0.5 * (y + jnp.sqrt(y * y + 4.0))
    phi_min = 0.5 * (x_min - y) * (x_min - y) - jnp.log(x_min)
    phase = u * (jnp.log(u) - 2.0 * phi_min)

    log_prefactor = (
        _cplx(PI * u / 2.0)
        + _cplx(1j * phase)
        + loggamma(_cplx(1.0 - 1j * u))
    )
    return jnp.exp(log_prefactor) * hyp1f1(u, y * y)


def amplification_safe(u, y):
    """
    F(u, y) with F = 1 for u ~ 0, where u*log(u) would give NaN.

    Parameters
    ----------
    u : float
        Half the dimensionless frequency, u = w/2.
    y : float
        Dimensionless source position.

    Returns
    -------
    complex
        Amplification factor F(u, y).
    """
    return lax.cond(u <= U_MIN, lambda u, y: ONE_C, amplification, u, y)


def frequency_to_u(f, Mlz):
    return 4.0 * PI * MSUN_SEC * Mlz * f


def wave_single_frequency(f, Mlz, y):
    return amplification_safe(frequency_to_u(_real(f), _real(Mlz)), _real(y))


def wave_vmap(freqs, Mlz, y):
    return jax.vmap(wave_single_frequency, in_axes=(0, None, None))(freqs, Mlz, y)


def _amplification_chunked(u_values, y, chunk_size):
    """
    vmap within blocks of chunk_size, scan over blocks to limit memory.

    Parameters
    ----------
    u_values : array, shape (n,)
        Half the dimensionless frequencies, u = w/2.
    y : float
        Dimensionless source position.
    chunk_size : int
        Size of chunk

    Returns
    -------
    jnp.array shape (n,)
        Amplification factor F(u, y) for each u.
    """
    n = u_values.shape[0]
    blocks = jnp.pad(u_values, (0, (-n) % chunk_size)).reshape((-1, chunk_size))

    def evaluate_block(carry, u_block):
        return carry, jax.vmap(amplification_safe, in_axes=(0, None))(u_block, y)

    _, values = lax.scan(evaluate_block, None, blocks)
    return values.reshape(-1)[:n]


@partial(jax.jit, static_argnames=("chunk_size",))
def wave_u_chunked(u_values, y, chunk_size):
    return _amplification_chunked(_real(u_values), _real(y), chunk_size)


@partial(jax.jit, static_argnames=("chunk_size",))
def wave_chunked(freqs, Mlz, y, chunk_size):
    u_values = frequency_to_u(_real(freqs), _real(Mlz))
    return _amplification_chunked(u_values, _real(y), chunk_size)

def amplification_factor(w, y, chunk_size=10000):
    """
    Returns the amplifcation factor at dimensionless frequency w.
    Conjugated to match the LAL convention

    Parameters
    ----------
    w : array
        Dimensionless frequencies.
    y : float
        Dimensionless source position.
    chunk_size : int
        Number of values evaluated in parallel.

    Returns
    -------
    jnp.array
        Amplification factor.
    """
    w = jnp.asarray(w, dtype=jnp.float64)
    values = wave_u_chunked(w.reshape(-1)/2, y, chunk_size=chunk_size)
    return jnp.conj(values).reshape(w.shape)


class AmplificationFactor:
    """
    Amplification factor F(f, M_L, y)
    with frequency f in Hz and redshifted lens mass in solar masses.

    Parameters
    ---------------
    frequency : array
        Frequencies in Hz.
    parameters : dict
        Must contain redshifted lens mass in solar masses M_L
        and dimensionless source offset y.


    Returns
    -------
    jnp.array
        Amplification factor.
    """

    parameter_names = ("M_lens", "y")

    def __call__(self, frequency, parameters):
        w = 8*jnp.pi*MSUN_SEC*parameters["M_lens"]*frequency
        return amplification_factor(w, parameters["y"])

@jax.tree_util.register_pytree_node_class
class SplineAmplification:
    """
    Amplification factor F(f, M_L, y) from a precomputed quintic spline table.

    Loads the knots and coefficients written by build_table and evaluates the
    spline.

    The class is registered as a JAX PyTree with the knot and coefficient
    arrays as leaves, so an instance can be passed as an argument to jitted
    or vmapped functions.

    Parameters
    ----------
    filename : str
        .npz file produced by build_table.

    Attributes
    ----------
    t_w, t_y : array
        Knot vectors in w and y.
    coefficients : complex array, shape (n_w, n_y)
        Spline coefficients.
    """

    def __init__(self, filename):
        with np.load(filename) as data:
            self.t_w = jnp.asarray(data['t_w'])
            self.t_y = jnp.asarray(data['t_y'])
            self.coefficients = jnp.asarray(data['coefficients'])

    def tree_flatten(self):
        return (self.t_w, self.t_y, self.coefficients), None

    @classmethod
    def tree_unflatten(cls, auxiliary, arrays):
        obj = object.__new__(cls)
        obj.t_w, obj.t_y, obj.coefficients = arrays
        return obj

    def evaluate_w(self, w, y):
        w, y = jnp.asarray(w), jnp.asarray(y)
        iw, bw = basis(w, self.t_w)
        iy, by = basis(y, self.t_y)
        patch = self.coefficients[iw[..., :, None], iy[..., None, :]]
        value = jnp.sum(patch*bw[..., :, None]*by[..., None, :], axis=(-2, -1))
        # Out-of-table queries are not valid waveform values; do not extrapolate.
        valid = (w >= self.t_w[5]) & (w <= self.t_w[-6]) & (y >= self.t_y[5]) & (y <= self.t_y[-6])
        return jnp.where(valid, value, jnp.nan+1j*jnp.nan)

    parameter_names = ("M_lens", "y")

    def __call__(self, frequency, parameters):
        w = 8*jnp.pi*MSUN_SEC*parameters["M_lens"]*frequency
        return self.evaluate_w(w, parameters["y"])