import numpy as np
import pytest

from magbotsim import GripperMagBotsAPM4330Params
from magbotsim.envs_without_rl_api.magbots.gripper_application_example import GripperMagBotApplicationExampleEnv
from magbotsim.envs_without_rl_api.magbots.gripper_example_env import GripperMagBotExampleEnv
from magbotsim.envs_without_rl_api.magbots.sixD_platform_application_example_env import SixDPlatformMagBotApplicationExampleEnv
from magbotsim.envs_without_rl_api.magbots.sixD_platform_example_env import SixDPlatformMagBotExampleEnv


@pytest.fixture
def no_window(monkeypatch):
    """Fail if a viewer is created: the tests run without a display."""

    def refuse(*args, **kwargs):
        raise AssertionError('a viewer was created although render_mode is None')

    monkeypatch.setattr('magbotsim.basic_magbot_env.rendering.MujocoViewerCollection', refuse)


@pytest.mark.parametrize(
    'env_class',
    [
        SixDPlatformMagBotExampleEnv,
        GripperMagBotExampleEnv,
        SixDPlatformMagBotApplicationExampleEnv,
        GripperMagBotApplicationExampleEnv,
    ],
)
def test_magbot_example_envs_run_without_a_viewer(env_class, no_window):
    env = env_class(render_mode=None)
    assert env.render_mode is None
    assert not hasattr(env, 'viewer_collection')
    assert env.render() is None
    env.close()


def test_6d_platform_example_env_steps_without_a_viewer(no_window):
    env = SixDPlatformMagBotExampleEnv(render_mode=None)
    setposes = np.array([[0.56, 0.36, 0.24, 0.0, 0.0, 0.0], [1.32, 0.36, 0.2661825, 0.0, 0.0, np.deg2rad(-45.0)]])
    time_before = env.data.time
    env.step(platform_setposes=setposes, num_cycles=10)
    assert env.data.time == pytest.approx(time_before + 10 * env.cycle_time)
    env.close()


def test_gripper_example_env_steps_without_a_viewer(no_window):
    params = GripperMagBotsAPM4330Params()
    z = (params.z_p_max - 0.01 - params.z_p_min) / 2 + params.z_p_min + params.n + 0.001
    env = GripperMagBotExampleEnv(render_mode=None)
    setposes = np.array([[0.56, 0.36, z, 0.0, 0.0, 0.0, 0.0], [1.52, 0.48, z, 0.0, 0.0, 0.0, 0.0]])
    time_before = env.data.time
    env.step(gripper_setposes=setposes, single_track=np.array([False, True]), num_cycles=10)
    assert env.data.time == pytest.approx(time_before + 10 * env.cycle_time)
    env.close()
