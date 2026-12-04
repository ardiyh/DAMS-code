import numpy as np

from analysis.run_operational import OP_GRID


def test_operational_grids_are_increasing_and_keep_the_trivial_limits():
    ramp, cong = OP_GRID["ramp"], OP_GRID["congestion"]
    assert all(a < b for a, b in zip(ramp, ramp[1:]))
    assert all(a < b for a, b in zip(cong, cong[1:]))
    assert ramp[0] == -1.0 and 0.20 in ramp and len(ramp) == 131
    assert cong[0] == -np.inf and cong[-1] == 3.0 and 0.60 in cong and len(cong) == 96
