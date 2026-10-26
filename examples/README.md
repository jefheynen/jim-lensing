# Point-mass run example

Run all commands from the repository root

## 1. Build the interpolation table

```bash
python examples/build_table.py
```

This computes the point-mass amplification factor on a grid, fits quintic splines to it, and
saves the result to `tables/interpolation.npz`. It only needs to be done once.

## 2. Run an injection

With the interpolation table:

```bash
python examples/single_injection.py --table tables/interpolation.npz
```

With the amplification factor computed directly (slower, no table needed):

```bash
python examples/single_injection.py
```

## Output

- `runs/posterior.npz`: posterior samples
- `runs/truth.npz`: injected parameters
