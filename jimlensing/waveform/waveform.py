from jimgw.core.single_event.waveform import RippleIMRPhenomD

from ..models.point_mass.amplification import DirectAmplification


class LensedIMRPhenomD(RippleIMRPhenomD):
    """
    Lensed wrapper around the IMRPhenomD waveform model in ripple.

    M_lens is the redshifted lens mass in solar masses; frequency is in Hz.
    Parameters
    ----------
    f_ref : float
        Reference frequency in Hz.
    amplification: callable, optional
        Specifies which amplification to be used (Interpolated or direct).
    """

    def __init__(
            self,
            amplification=None,
            f_ref=20.0
        ):
        super().__init__(f_ref=f_ref)
        self.amplification = (
            DirectAmplification() if amplification is None else amplification
        )

    @property
    def parameter_names(self):
        return super().parameter_names + ('M_lens', 'y')

    def __call__(self, frequency, parameters):
        polarizations = super().__call__(frequency, parameters)
        factor = self.amplification(frequency, parameters['M_lens'], parameters['y'])
        return {name: factor * strain for name, strain in polarizations.items()}