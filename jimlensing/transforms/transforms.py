import jax.numpy as jnp
from jimgw.core.transforms import NtoMTransform


class PhenomenologicalTransform(NtoMTransform):
    """
    Maps parameters sampled through inverse CDF sampling
    to physical phenomenological lens parameters.

        u_N           -> N        discrete uniform on {1, ..., max_images}
        log10_mu_rel  -> mu_rel   log-uniform
        u_n           -> n        discrete uniform on {0, 0.5, 1}

    Parameters
    ----------
    max_images : int
        Maximum number of images.
    """

    def __init__(self, max_images):
        K = max_images
        self.max_images = K
        super().__init__((
            ['u_N'] + [f'log10_mu_rel{i}' for i in range(1, K)] + [f'u_n{i}' for i in range(K)],
            ['N'] + [f'mu_rel{i}' for i in range(1, K)] + [f'n{i}' for i in range(K)],
        ))
        self.transform_func = self._transform

    def _transform(self, x):
        K = self.max_images
        out = {'N': 1 + jnp.minimum(jnp.floor(K*x['u_N']), K - 1)}
        out.update({f'mu_rel{i}': 10.0**x[f'log10_mu_rel{i}'] for i in range(1, K)})
        out.update({f'n{i}': jnp.minimum(jnp.floor(3.0*x[f'u_n{i}']), 2.0)/2.0 for i in range(K)})
        return out

    def backward(self, y):
        K = self.max_images
        x = dict(y)
        x["u_N"] = (y.pop("N") - 0.5)/K
        for i in range(1, K):
            x[f"log10_mu_rel{i}"] = jnp.log10(x.pop(f"mu_rel{i}"))
        for i in range(K):
            x[f"u_n{i}"] = (2.0*x.pop(f"n{i}") + 0.5)/3.0
        return x

class SpinSphericalToCartesianTransform(NtoMTransform):
    """
    Maps spin magnitudes and angles to Cartesian spin components.

    tilt_i is the angle between spin i and the orbital angular momentum,
    phi_i the azimuthal angle of spin i in the orbital plane.
    """
 
    def __init__(self):
        super().__init__((
            ["a_1", "tilt_1", "phi_1", "a_2", "tilt_2", "phi_2"],
            ["s1_x", "s1_y", "s1_z", "s2_x", "s2_y", "s2_z"],
        ))
        self.transform_func = self._transform
 
    def _transform(self, x):
        out = {}
        for i in (1, 2):
            a, tilt, phi = x[f"a_{i}"], x[f"tilt_{i}"], x[f"phi_{i}"]
            out[f"s{i}_x"] = a*jnp.sin(tilt)*jnp.cos(phi)
            out[f"s{i}_y"] = a*jnp.sin(tilt)*jnp.sin(phi)
            out[f"s{i}_z"] = a*jnp.cos(tilt)
        return out
