import jax.numpy as jnp


def phenomenological_parameter_names(num_images):
    """
    Parameter names of a phenomenological model with num_images images.

    Parameters
    ----------
    num_images : int
        Number of images.

    Returns
    -------
    tuple of str
    """
    mu = [f"mu_rel{i}" for i in range(1, num_images)]
    dt = [f"dt{i}" for i in range(1, num_images)]
    n = [f"n{i}" for i in range(num_images)]
    return (*mu, *dt, *n)


def phenomenological_amplification(frequency, mu_rel, dt, morse, active=None):
    """
    Sum of images, each with a magnification, time delay and Morse phase.

    Parameters
    ----------
    frequency : array, shape (n_f,)
        Frequencies in Hz.
    mu_rel : array, shape (K,)
        Magnifications relative to the first image.
    dt : array, shape (K,)
        Time delays relative to the first image, in seconds.
    morse : array, shape (K,)
        Morse indices.
    active : array, shape (K,), optional
        1 for images that contribute, 0 for images that are switched off.

    Returns
    -------
    complex array, shape (n_f,)
        Amplification factor.
    """
    f = jnp.asarray(frequency)[:, None]
    phase = -2j*jnp.pi*f*dt[None, :] + 1j*jnp.pi*morse[None, :]
    mags = jnp.sqrt(jnp.abs(mu_rel))
    if active is not None:
        mags = mags*active
    return jnp.sum(mags[None, :]*jnp.exp(phase), axis=1)


class PhenomenologicalAmplification:
    """
    Phenomenological model with num_images images.

    Parameters
    ----------
    num_images : int
        Number of images, at least 1.
    """

    def __init__(self, num_images=2, variable_num_images = True):
        if num_images < 1:
            raise ValueError("num_images must be >= 1")
        self.num_images = num_images
        self.variable_num_images = variable_num_images

    @property
    def parameter_names(self):
        names = phenomenological_parameter_names(self.num_images)
        return (('N',) + names) if self.variable_num_images else names


    def __call__(self, frequency, parameters):
        """
        Amplification factor at the given frequencies.

        Parameters
        ----------
        frequency : array
            Frequencies in Hz.
        parameters : dict
            Must contain the names in parameter_names. dt_i is the delay of
            image i relative to image i - 1.

        Returns
        -------
        complex array, same shape as frequency
            Amplification factor.
        """
        K = self.num_images
        mu = jnp.array([1.0] + [parameters[f"mu_rel{i}"] for i in range(1, K)])
        steps = jnp.array([0.0] + [parameters[f"dt{i}"] for i in range(1, K)])
        dt = jnp.cumsum(steps)
        morse = jnp.array([parameters[f"n{i}"] for i in range(K)])
        active = None
        if self.variable_num_images:
            active = (jnp.arange(K) < parameters['N']).astype(mu.dtype)
        return phenomenological_amplification(frequency, mu, dt, morse, active)