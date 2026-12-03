"""
Point-mass lensed injection and recovery.
Without --table the amplification factor is computed directly; with --table it is
interpolated from a table made with build_table.py (faster).

Usage: python examples/single_injection.py --table tables/interpolation.npz
"""
import argparse
from pathlib import Path
import time

import jax
jax.config.update('jax_enable_x64', True)

import jax.numpy as jnp
import numpy as np

from jimgw.core.jim import Jim
from jimgw.core.prior import CombinePrior, UniformPrior, SinePrior, CosinePrior, PowerLawPrior
from jimgw.core.transforms import (
    BoundToBound, CosineTransform, SineTransform, PowerLawTransform,
    reverse_bijective_transform,
)
from jimgw.core.single_event.detector import get_H1, get_L1, get_V1
from jimgw.core.single_event.likelihood import TransientLikelihoodFD
from jimgw.core.single_event.transforms import MassRatioToSymmetricMassRatioTransform
from jimgw.core.single_event.waveform import RippleIMRPhenomD
from jimgw.samplers.config import BlackJAXNSAWConfig
from jimlensing.models import point_mass
from jimlensing.waveform import LensedWaveform

ASD_DIR = Path(__file__).resolve().parents[1]/'data/asds'
ASD_FILES = dict(H1='aLIGO_O4_high_asd.txt', L1='aLIGO_O4_high_asd.txt', V1='AdV_asd.txt')
DURATION, SAMPLING_FREQUENCY, TRIGGER_TIME = 4., 4096., 1126259642.413
F_MIN, F_MAX, F_REF = 20., 1024., 20.


def make_problem(table=None, asd_dir=ASD_DIR):
    bounds = dict(M_c=(20., 50.), q=(0.5, 1.), s1_z=(-0.8, 0.8),
                  s2_z=(-0.8, 0.8), t_c=(-0.1, 0.1), phase_c=(0., 2*jnp.pi),
                  psi=(0., jnp.pi), ra=(0., 2*jnp.pi), M_lens=(10., 5000.), y=(0.1, 3.))
    prior = CombinePrior([
        *[UniformPrior(lo, hi, parameter_names=[name]) for name, (lo, hi) in bounds.items()],
        SinePrior(parameter_names=['iota']), CosinePrior(parameter_names=['dec']),
        PowerLawPrior(100., 1250., 2., parameter_names=['d_L']),
    ])
    to_unit = lambda name, lo, hi: BoundToBound(
        name_mapping=([name], [name+'_unit']),
        original_lower_bound=lo, original_upper_bound=hi,
        target_lower_bound=0., target_upper_bound=1.,
    )
    transforms = [to_unit(name, lo, hi) for name, (lo, hi) in bounds.items()]
    transforms += [
        CosineTransform(name_mapping=(['iota'], ['cos_iota'])),
        to_unit('cos_iota', -1., 1.),
        SineTransform(name_mapping=(['dec'], ['sin_dec'])),
        to_unit('sin_dec', -1., 1.),
        reverse_bijective_transform(PowerLawTransform(
            name_mapping=(['d_L_unit'], ['d_L']), xmin=100., xmax=1250., alpha=2.,
        )),
    ]

    keys = jax.random.split(jax.random.key(20260921), 2)
    truth = {name: samples[0] for name, samples in prior.sample(keys[0], 1).items()}
    physical_truth = MassRatioToSymmetricMassRatioTransform.forward(truth)

    amplification = point_mass.SplineAmplification(table) if table else point_mass.AmplificationFactor()
    waveform = LensedWaveform(RippleIMRPhenomD(f_ref=F_REF), amplification)

    detectors = [get_H1(), get_L1(), get_V1()]
    for detector in detectors:
        detector.load_and_set_psd(asd_file=str(asd_dir/ASD_FILES[detector.name]))
        detector.simulate_and_set_noise(
            duration=DURATION, sampling_frequency=SAMPLING_FREQUENCY,
            trigger_time=TRIGGER_TIME, f_min=F_MIN, f_max=F_MAX, rng_key=keys[1],
        )
        detector.inject_signal(waveform, physical_truth)
    likelihood = TransientLikelihoodFD(
        detectors, waveform=waveform, f_min=F_MIN, f_max=F_MAX,
    )
    return prior, transforms, truth, likelihood


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--table', help='Use the interpolation table instead of direct amplification factor computation')
    parser.add_argument('--asd-dir', type=Path, default=ASD_DIR, help='Directory containing the H/L/V ASD text files')
    parser.add_argument('--check-only', action='store_true', help='Inject and evaluate the likelihood; do not sample')
    args = parser.parse_args()
    print('JAX devices:', jax.devices())
    prior, transforms, truth, likelihood = make_problem(args.table, args.asd_dir)
    physical_truth = MassRatioToSymmetricMassRatioTransform.forward(truth)
    print('Injected parameters:', {k: float(v) for k, v in truth.items()})
    print('Native log likelihood at truth:', float(likelihood.evaluate(physical_truth)))
    jim = Jim(
        likelihood, prior, sample_transforms=transforms,
        likelihood_transforms=[MassRatioToSymmetricMassRatioTransform],
        periodic=['phase_c_unit', 'psi_unit', 'ra_unit'], seed=20260922,
        sampler_config=BlackJAXNSAWConfig(
            n_live=1000, n_delete_frac=0.5, n_target=60,
            max_mcmc=5000, termination_dlogz=0.1,
        ),
    )
    if args.check_only:
        print('everything loaded. no recovery')
        return
    started = time.perf_counter()
    jim.sample()
    print('Elapsed seconds:', time.perf_counter()-started)
    print('Diagnostics:', jim.get_diagnostics())
    Path('runs').mkdir(exist_ok=True)
    np.savez('runs/posterior.npz', **jim.get_samples())
    np.savez('runs/truth.npz', **truth)


if __name__ == '__main__':
    main()