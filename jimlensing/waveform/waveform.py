from ripplegw.interfaces import DistanceScaledWaveform, FrequencyDomainWaveform


class LensedWaveform(FrequencyDomainWaveform, DistanceScaledWaveform):
    """Any frequency-domain waveform multiplied by a lens amplification factor."""

    def __init__(self, waveform, lens_model):
        super().__init__()
        self.waveform = waveform
        self.lens_model = lens_model

    @property
    def parameter_names(self):
        return tuple(self.waveform.parameter_names) + tuple(self.lens_model.parameter_names)

    def __call__(self, frequency, params):
        polarizations = self.waveform(frequency, params)
        factor = self.lens_model(frequency, params)
        return {name: factor*strain for name, strain in polarizations.items()}
