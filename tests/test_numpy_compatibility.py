import subprocess
import sys

# NumPy 1.24 to 1.26 have no ``np.bool`` (it was removed in 1.24 and is back in 2.0). Removing it from the running NumPy,
# after MagBotSim's dependencies are imported, shows that MagBotSim neither imports nor uses it, whichever NumPy the tests
# run on.
WITHOUT_NP_BOOL = """
import numpy as np
import numpy.ma
import gymnasium as gym
import matplotlib.pyplot
import mujoco
import pettingzoo
import scipy.spatial.transform
import shapely

if hasattr(np, 'bool'):
    del np.bool

import magbotsim
from magbotsim import MoverImpedanceController

gym.register_envs(magbotsim)
env = gym.make('StateBasedPushBoxEnv-v0', render_mode=None)
env.reset(seed=0)
for _ in range(3):
    env.step(env.action_space.sample())
env.close()

env = magbotsim.BasicMagBotEnv(layout_tiles=np.ones((2, 2)), num_movers=2, render_mode=None)
env.check_mover_collision(mover_names=env.mover_names, c_size=env.c_size)
controller = MoverImpedanceController(model=env.model, mover_joint_name=env.mover_joint_names[0], mover_half_height=env.mover_size[0, 2])
controller.set_joint_mask(np.array([1, 1, 1, 0, 0, 1]))
assert controller.joint_mask.dtype == bool
env.close()
print('ok')
"""


def test_runs_with_a_numpy_without_np_bool():
    result = subprocess.run([sys.executable, '-c', WITHOUT_NP_BOOL], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == 'ok'
