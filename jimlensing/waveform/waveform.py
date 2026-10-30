from jimgw.core.single_event.waveform import RippleIMRPhenomD


class LensedIMRPhenomD(RippleIMRPhenomD):
    """
    IMRPhenomD waveform multiplied by the amplification factor of a lens model.

    Uses native Ripple parameters (including eta), plus the parameters of the
    lens model. Convert q to eta with Jim's likelihood transform, not inside
    the model. Frequency is in Hz.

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