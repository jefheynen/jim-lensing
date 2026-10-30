import jax
import jax.numpy as jnp
import numpy as np
from scipy.interpolate import RectBivariateSpline
from ..models.point_mass.amplification import MSUN_SEC, amplification_factor


def build_table(w, y, filename):
    """
    Precompute a quintic spline table of the amplification factor.

    The knots and complex coefficients are saved so that SplineAmplification
    can evaluate the spline in JAX, without scipy.

    Parameters
    ----------
    w : array, shape (n_w,)
        Dimensionless frequencies, strictly increasing.
    y : array, shape (n_y,)
        Source positions, strictly increasing.
    filename : str
        Output .npz file.

    Saves
    ------------
    t_w : array, shape (n_w + 6,)
        Knots in w. The endpoints are repeated six times and the interior
        knots are w[3:-3].
    t_y : array, shape (n_y + 6,)
        Knots in y, built the same way.
    coefficients : complex array, shape (n_w, n_y)
        Spline coefficients, real part + 1j * imaginary part.
    """
    values = np.empty((len(w), len(y)), dtype=complex)
    for j, position in enumerate(y):
        values[:, j] = np.asarray(amplification_factor(w, position))
        print(f'Table row {j+1}/{len(y)}', flush=True)
    real = RectBivariateSpline(w, y, values.real, kx=5, ky=5, s=0)
    imag = RectBivariateSpline(w, y, values.imag, kx=5, ky=5, s=0)
    tw, ty = real.get_knots()
    coefficients = (real.get_coeffs()+1j*imag.get_coeffs()).reshape(len(w), len(y))
    np.savez(filename, t_w=tw, t_y=ty, coefficients=coefficients)

def basis(x, knots):
    """
    Quintic B-spline basis functions at x. Indices
    of coefficiencts and values computed with the 
    Cox-de Boor recursion so a spline can be evaluated as
    sum(coefficients[indices] * weights).

    Parameters
    ----------
    x : array
        Evaluation points
    knots : array
        Knot vector of the spline, as returned by scipy's get_knots().

    Returns
    -------
    indices : int array, shape x.shape + (6,)
        Indices of the six contributing coefficients.
    weights : array, shape x.shape + (6,)
        Values of the six basis functions at x.
    """
    span = jnp.clip(jnp.searchsorted(knots, x, side='right')-1, 5, len(knots)-7)
    weights = jnp.zeros(x.shape+(6,)).at[..., 0].set(1.)
    for order in range(1, 6):
        saved = jnp.zeros_like(x)
        for r in range(order):
            right = knots[span+r+1]-x
            left = x-knots[span+1-order+r]
            term = weights[..., r]/(right+left)
            weights = weights.at[..., r].set(saved+right*term)
            saved = left*term
        weights = weights.at[..., order].set(saved)
    return span[..., None]-5+jnp.arange(6), weights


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