from jimgw.core.single_event.waveform import RippleIMRPhenomD

from .. import models


class LensedIMRPhenomD(RippleIMRPhenomD):
    """
    IMRPhenomD waveform multiplied by the amplification factor of a lens model.

    Parameters
    ----------
    lens_model : str
        Name of a module in jimlensing.models. The module must
        define LENS_PARAMETERS and DirectAmplification.
    amplification : callable, optional
        Called as amplification(frequency, *lens_parameters). Defaults to the
        lens model's DirectAmplification(); pass e.g. a SplineAmplification to
        use a precomputed table instead.
    f_ref : float
        Reference frequency in Hz.
    """

    def __init__(self, lens_model="point_mass", amplification=None, f_ref=20.0):
        super().__init__(f_ref=f_ref)
        if not hasattr(models, lens_model):
            raise ValueError(
                f"Unknown lens model '{lens_model}'. Available: {models.__all__}"
            )
        self.lens_model = lens_model
        self.lens_module = getattr(models, lens_model)
        self.lens_parameters = tuple(self.lens_module.LENS_PARAMETERS)
        self.amplification = (
            self.lens_module.DirectAmplification() if amplification is None else amplification
        )

    @property
    def parameter_names(self):
        return tuple(super().parameter_names) + self.lens_parameters

    def __call__(self, frequency, parameters):
        polarizations = super().__call__(frequency, parameters)
        lens_values = [parameters[name] for name in self.lens_parameters]
        factor = self.amplification(frequency, *lens_values)
        return {name: factor * strain for name, strain in polarizations.items()}