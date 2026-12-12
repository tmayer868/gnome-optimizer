from pathlib import Path

import numpy as np
import pytest
import torch
from scipy.io import loadmat, savemat

from experiments.pinns import allen_cahn_pinn as ac
from experiments.pinns import generate_allen_cahn_reference as generator
from experiments.reference_solutions import REFERENCE_SOLUTIONS_DIR


@pytest.mark.parametrize('reference, filename, expected', [
    ('highres', 'allen_cahn_highres_8191_tight.mat', 2.),
    ('jaxpi', 'allen_cahn.mat', 3.),
])
def test_default_loader_selects_correct_cache(tmp_path, monkeypatch, reference, filename, expected):
    for name, value in [('allen_cahn_highres.mat', 1.),
                        ('allen_cahn_highres_8191_tight.mat', 2.),
                        ('allen_cahn.mat', 3.)]:
        savemat(tmp_path / name, {'t': [[0., 1.]], 'x': [[-1., 0., 1.]],
                                 'usol': np.full((2, 3), value)})

    requested = []

    def cache_path(name, legacy_paths):
        requested.append(name)
        return str(tmp_path / name)

    monkeypatch.setattr(ac, 'cached_reference_path', cache_path)
    monkeypatch.setattr(generator, 'generate_allen_cahn_reference',
                        lambda *a, **kw: pytest.fail('Existing cache must be reused'))
    t, x, u = ac.allen_cahn_reference(reference=reference)
    assert requested == [filename]
    assert t.shape == (2,) and x.shape == (3,) and u.shape == (2, 3)
    assert t.dtype == x.dtype == u.dtype == torch.float64
    assert (u == expected).all()


def test_missing_highres_generates_8191_with_tight_tolerances(tmp_path, monkeypatch):
    target = tmp_path / 'allen_cahn_highres_8191_tight.mat'
    monkeypatch.setattr(ac, 'cached_reference_path', lambda *a: str(target))
    calls = []

    def solve(modes, t, *, rtol, atol):
        calls.append((modes, rtol, atol))
        x = -1 + 2 * np.arange(modes) / modes
        # Exercise actual generation, saving, and loading without an expensive solve.
        return generator.SpectralSolution(t, x, np.ones((len(t), modes)), nfev=1)

    monkeypatch.setattr(generator, 'solve_allen_cahn', solve)
    t, x, u = ac.allen_cahn_reference(reference='highres')
    assert calls == [(8191, 2e-13, 2e-15), (4095, 2e-13, 2e-15)]
    assert t.shape == (201,) and x.shape == (8192,) and u.shape == (201, 8192)
    data = loadmat(target)
    assert data['modes'].item() == 8191 and data['check_modes'].item() == 4095
    assert data['rtol'].item() == 2e-13 and data['atol'].item() == 2e-15
    args = generator.parse_args([])
    assert (args.modes, args.check_modes, args.time_steps) == (8191, 4095, 200)
    assert (args.rtol, args.atol) == (2e-13, 2e-15)
    assert Path(args.output) == Path(generator.DEFAULT_OUTPUT)
    assert Path(args.output) == REFERENCE_SOLUTIONS_DIR / ac.HIGHRES_REFERENCE_NAME
