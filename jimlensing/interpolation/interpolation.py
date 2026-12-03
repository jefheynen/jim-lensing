import jax
import jax.numpy as jnp
import numpy as np
from scipy.interpolate import RectBivariateSpline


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
    from ..models.point_mass.amplification import amplification_factor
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
