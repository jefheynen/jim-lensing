"""
Phenomenologically lensed injection and recovery.

Usage:
python examples/phenomenological_injection.py --check-only 
to check if everything loads properly
python examples/phenomenological_injection.py --out outdir

"""
import argparse
import importlib.metadata
from pathlib import Path
import time

import jax
jax.config.update('jax_enable_x64', True)

import jax.numpy as jnp
import numpy as np

from jimgw.core.jim import Jim
from jimgw.core.prior import (
    CombinePrior, UniformPrior, SinePrior, CosinePrior, PowerLawPrior, UniformSpherePrior,
)
from jimgw.core.transforms import (
    BoundToBound, CosineTransform, SineTransform, PowerLawTransform,
    reverse_bijective_transform,
)
from jimgw.core.single_event.detector import get_H1, get_L1, get_V1
from jimgw.core.single_event.likelihood import TransientLikelihoodFD
from jimgw.core.single_event.transforms import (
    MassRatioToSymmetricMassRatioTransform,
    SphereSpinToCartesianSpinTransform,
)
from jimgw.core.single_event.waveform import RippleIMRPhenomXPHM
from jimgw.samplers.config import BlackJAXNSAWConfig
from jimlensing.models import phenomenological
from jimlensing.transforms import PhenomenologicalTransform
from jimlensing.waveform import LensedWaveform

RUN_DIR = Path('runs')

TRIGGER_TIME = 1126259462.4
DURATION = 4.
SAMPLING_FREQUENCY = 2048.
F_MIN, F_MAX, F_REF = 20., 1024., 20.

MAX_IMAGES = 5
MAX_SPIN = 0.99

LIKELIHOOD_TRANSFORMS = [
    MassRatioToSymmetricMassRatioTransform,
    SphereSpinToCartesianSpinTransform('s1'),
    SphereSpinToCartesianSpinTransform('s2'),
    PhenomenologicalTransform(MAX_IMAGES),
]

INJECTED_N = 3
INJECTED_MU_REL = (0.7, 0.5)
INJECTED_DT = (0.05, 0.08)
INJECTED_MORSE = (0.0, 0.5, 1.0, 0.0, 0.0)


def to_physical(parameters):
    for transform in LIKELIHOOD_TRANSFORMS:
        parameters = transform.forward(parameters)
    return parameters


def injection_parameters():
    truth = dict(
        M_c=30.,
        q=0.8,
        s1_mag=0.3, s1_theta=0.5, s1_phi=1.0,
        s2_mag=0.2, s2_theta=1.0, s2_phi=4.0,
        d_L=1500.,
        iota=2.7,
        ra=1.375,
        dec=-1.21,
        psi=2.66,
        phase_c=1.3,
        t_c=0.0,  # only used for the injection; the likelihood marginalizes over time
    )
    lens = {'N': INJECTED_N}
    for i in range(1, MAX_IMAGES):
        lens[f'mu_rel{i}'] = INJECTED_MU_REL[i - 1] if i < INJECTED_N else 1.0
        lens[f'dt{i}'] = INJECTED_DT[i - 1] if i < INJECTED_N else 0.1 #value is arbitary but has to lie in prior
    for i in range(MAX_IMAGES):
        lens[f'n{i}'] = INJECTED_MORSE[i]
    truth.update(PhenomenologicalTransform(MAX_IMAGES).backward(lens))
    return truth


def make_prior():
    bounds = {
        "M_c": (20., 50.),
        "q": (0.25, 1.),
        "s1_phi": (0., 2*jnp.pi),
        "s2_phi": (0., 2*jnp.pi),
        "s1_mag": (0., MAX_SPIN),
        "s2_mag": (0., MAX_SPIN),
        "phase_c": (0., 2*jnp.pi),
        "psi": (0., jnp.pi),
        "ra": (0., 2*jnp.pi),
        "u_N": (0., 1.),
    }
    for i in range(1, MAX_IMAGES):
        bounds[f'log10_mu_rel{i}'] = (-2., 2.)
        bounds[f'dt{i}'] = (0.001, 1.0)
    for i in range(MAX_IMAGES):
        bounds[f'u_n{i}'] = (0., 1.)

    sphere = ('s1_mag', 's2_mag', 's1_phi', 's2_phi')
    prior = CombinePrior([
        *[UniformPrior(lo, hi, parameter_names=[name])
          for name, (lo, hi) in bounds.items() if name not in sphere],
        UniformSpherePrior(parameter_names=['s1'], max_mag=MAX_SPIN),
        UniformSpherePrior(parameter_names=['s2'], max_mag=MAX_SPIN),
        SinePrior(parameter_names=['iota']),
        CosinePrior(parameter_names=['dec']),
        PowerLawPrior(100., 4000., 2., parameter_names=['d_L']),
    ])

    to_unit = lambda name, lo, hi: BoundToBound(
        name_mapping=([name], [name+'_unit']),
        original_lower_bound=lo,
        original_upper_bound=hi,
        target_lower_bound=0.,
        target_upper_bound=1.,
    )
    transforms = [to_unit(name, lo, hi) for name, (lo, hi) in bounds.items()]
    for angle in ('iota', 's1_theta', 's2_theta'):
        transforms += [
            CosineTransform(name_mapping=([angle], [f'cos_{angle}'])),
            to_unit(f'cos_{angle}', -1., 1.),
        ]
    transforms += [
        SineTransform(name_mapping=(['dec'], ['sin_dec'])),
        to_unit('sin_dec', -1., 1.),
        reverse_bijective_transform(PowerLawTransform(
            name_mapping=(['d_L_unit'], ['d_L']), xmin=100., xmax=4000., alpha=2.,
        )),
    ]
    return prior, transforms


def make_problem(truth):
    waveform = LensedWaveform(
        RippleIMRPhenomXPHM(f_ref=F_REF),
        phenomenological.AmplificationFactor(MAX_IMAGES, variable_num_images=True),
    )
    noise_key = jax.random.key(20260921)
    detectors = [get_H1(), get_L1(), get_V1()]
    for detector in detectors:
        detector.load_and_set_psd()
        detector.simulate_and_set_noise(
            duration=DURATION,
            sampling_frequency=SAMPLING_FREQUENCY,
            trigger_time=TRIGGER_TIME,
            f_min=F_MIN,
            f_max=F_MAX,
            rng_key=noise_key,
        )
        detector.inject_signal(waveform, to_physical(truth))
    likelihood = TransientLikelihoodFD(
        detectors,
        waveform=waveform,
        f_min=F_MIN,
        f_max=F_MAX,
        time_marginalization={"tc_range": (-0.12, 0.12)},
    )
    return likelihood


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--check-only', action='store_true', help='Inject and evaluate the likelihood; do not sample')
    parser.add_argument('--out', type=str, default='phenomenological_injection', help='Output folder name')
    args = parser.parse_args()
    print('jimgw:', importlib.metadata.version('jimgw'))
    print('JAX devices:', jax.devices())

    truth = injection_parameters()
    prior, transforms = make_prior()
    likelihood = make_problem(truth)
    physical_truth = to_physical(truth)
    print('Injected N:', int(physical_truth['N']))
    print('Log likelihood at the injection:', float(likelihood.evaluate(physical_truth)))

    jim = Jim(
        likelihood,
        prior,
        sample_transforms=transforms,
        likelihood_transforms=LIKELIHOOD_TRANSFORMS,
        periodic=['phase_c_unit', 'psi_unit', 'ra_unit', 's1_phi_unit', 's2_phi_unit'],
        seed=20260922,
        sampler_config=BlackJAXNSAWConfig(
            n_live=2000,
            n_delete_frac=0.5,
            n_target=100,
            max_mcmc=5000,
            termination_dlogz=0.1,
        ),
    )
    if args.check_only:
        print('everything loaded. no recovery')
        return
    started = time.perf_counter()
    jim.sample()
    print('Elapsed seconds:', time.perf_counter()-started)
    print('Diagnostics:', jim.get_diagnostics())

    samples = {k: np.asarray(v) for k, v in jim.get_samples().items()}
    for name, values in to_physical(samples).items():
        if name not in samples:
            samples[name] = np.asarray(values)
    samples['N'] = samples['N'].astype(int)

    out = RUN_DIR/args.out
    out.mkdir(parents=True, exist_ok=True)
    np.savez(out/'posterior.npz', **samples)
    np.savez(out/'truth.npz', **{k: np.asarray(v) for k, v in truth.items()})


if __name__ == '__main__':
    main()