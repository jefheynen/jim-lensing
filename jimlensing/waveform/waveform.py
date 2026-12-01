import jax.numpy as jnp
from jaxnrsur import JaxNRSur
from jaxnrsur.NRSur7dq4 import NRSur7dq4Model
from jimgw.core.single_event.waveform import RippleIMRPhenomD, RippleIMRPhenomPv2


class LensedIMRPhenomD(RippleIMRPhenomD):
    """
    IMRPhenomD waveform multiplied by the amplification factor of a lens model.

    Uses native Ripple parameters (including eta), plus the parameters of the
    lens model. Convert q to eta with Jim's likelihood transform, not inside
    the model.

    Parameters
    ----------
    lens_model : object
        Amplification factor with a parameter_names attribute and a
        __call__(frequency, parameters) method.
    f_ref : float
        Reference frequency in Hz.
    """

    def __init__(self, lens_model, f_ref=20.0):
        super().__init__(f_ref=f_ref)
        self.lens_model = lens_model

    @property
    def parameter_names(self):
        return tuple(super().parameter_names) + tuple(self.lens_model.parameter_names)

    def __call__(self, frequency, parameters):
        polarizations = super().__call__(frequency, parameters)
        factor = self.lens_model(frequency, parameters)
        return {name: factor*strain for name, strain in polarizations.items()}

class LensedIMRPhenomPv2(RippleIMRPhenomPv2):
    """
    IMRPhenomPv2 waveform multiplied by the amplification factor of a lens model.

    Uses native Ripple parameters (including eta), plus the parameters of the
    lens model. Convert q to eta with Jim's likelihood transform, not inside
    the model.

    Parameters
    ----------
    lens_model : object
        Amplification factor with a parameter_names attribute and a
        __call__(frequency, parameters) method.
    f_ref : float
        Reference frequency in Hz.
    """

    def __init__(self, lens_model, f_ref=20.0):
        super().__init__(f_ref=f_ref)
        self.lens_model = lens_model

    @property
    def parameter_names(self):
        return tuple(super().parameter_names) + tuple(self.lens_model.parameter_names)

    def __call__(self, frequency, parameters):
        polarizations = super().__call__(frequency, parameters)
        factor = self.lens_model(frequency, parameters)
        return {name: factor*strain for name, strain in polarizations.items()}


class LensedNRSur:
    """
    NRSur7dq4 waveform multiplied by the amplification factor of a lens model.

    jaxnrsur generates the waveform in the time domain. It is evaluated on a
    grid of segment_length seconds at sampling_rate Hz, with the merger (t = 0)
    placed post_merger seconds before the end of the grid, and Fourier
    transformed with an FFT. The FFT result is shifted so that t = 0 is the
    time origin and then interpolated to the requested frequencies.

    Uses M_c, q = m2/m1 <= 1 (not eta, so no MassRatioToSymmetricMassRatioTransform)
    and the spin components s1_x, ..., s2_z, plus the parameters of the lens model.

    Parameters
    ----------
    lens_model : object
        Amplification factor with a parameter_names attribute and a
        __call__(frequency, parameters) method.
    segment_length : float
        Duration of the time grid in seconds. Use the data duration so that
        the FFT frequencies coincide with the data frequencies.
    sampling_rate : float
        Sampling rate of the time grid in Hz. Must be at least 2 * f_max.
    post_merger : float
        Time in seconds between the merger and the end of the grid.
    alpha_window : float
        Fraction of the surrogate length tapered at the start, passed to jaxnrsur.
    """

    source_parameter_names = (
        "M_c", "q",
        "s1_x", "s1_y", "s1_z",
        "s2_x", "s2_y", "s2_z",
        "d_L", "phase_c", "iota",
    )

    def __init__(
            self,
            lens_model,
            segment_length,
            sampling_rate,
            post_merger=2.0,
            alpha_window=0.1
        ):
        self.lens_model = lens_model
        model = NRSur7dq4Model()
        self.surrogate = JaxNRSur(model, segment_length, int(sampling_rate), alpha_window)

        n_samples = int(segment_length*sampling_rate)
        self.delta_t = 1.0/sampling_rate
        self.time = jnp.arange(n_samples)*self.delta_t - segment_length + post_merger
        self.grid_frequencies = jnp.fft.rfftfreq(n_samples, self.delta_t)
        self.time_shift = jnp.exp(-2j*jnp.pi*self.grid_frequencies*self.time[0])

    @property
    def parameter_names(self):
        return self.source_parameter_names + tuple(self.lens_model.parameter_names)

    def __call__(self, frequency, parameters):
        """
        Lensed plus and cross polarizations at the given frequencies.

        Parameters
        ----------
        frequency : array
            Frequencies in Hz.
        parameters : dict
            Must contain the names in parameter_names.
        Returns
        -------
        dict
            'p' and 'c': complex arrays, same shape as frequency.
        """
        q = parameters["q"]
        total_mass = parameters["M_c"]*(1.0 + q)**1.2/q**0.6
        surrogate_parameters = jnp.array([
            total_mass,
            parameters["d_L"],
            parameters["iota"],
            parameters["phase_c"],
            1.0/q,
            parameters["s1_x"], parameters["s1_y"], parameters["s1_z"],
            parameters["s2_x"], parameters["s2_y"], parameters["s2_z"],
        ])
        hp_td, hc_td = self.surrogate.get_waveform_td(self.time, surrogate_parameters)

        hp_grid = jnp.fft.rfft(hp_td)*self.delta_t*self.time_shift
        hc_grid = jnp.fft.rfft(hc_td)*self.delta_t*self.time_shift

        factor = self.lens_model(frequency, parameters)
        return {
            "p": factor*self._interpolate(frequency, hp_grid),
            "c": factor*self._interpolate(frequency, hc_grid),
        }

    def _interpolate(self, frequency, values):
        """Linear interpolation of a complex grid; exact when frequency is on the grid."""
        real = jnp.interp(frequency, self.grid_frequencies, values.real)
        imag = jnp.interp(frequency, self.grid_frequencies, values.imag)
        return real + 1j*imag