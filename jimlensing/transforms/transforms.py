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