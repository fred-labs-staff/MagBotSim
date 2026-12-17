##########################################################
# Copyright (c) 2026 Bielefeld University                #
##########################################################

import shutil
import tracemalloc

import gymnasium as gym
import mujoco
import numpy as np
import pytest

import magbotsim
from magbotsim import BasicMagBotEnv, BasicMagBotMultiAgentEnv, Recorder, Recording
from magbotsim.utils import recording
from magbotsim.utils.recording import RecordingError, RecordingIncompleteError

gym.register_envs(magbotsim)

SPEC = mujoco.mjtState.mjSTATE_INTEGRATION
PHYSICS = mujoco.mjtState.mjSTATE_PHYSICS


def get_state(model: mujoco.MjModel, data: mujoco.MjData, spec: int = SPEC) -> np.ndarray:
    state = np.empty(mujoco.mj_stateSize(model, spec))
    mujoco.mj_getState(model, data, state, spec)
    return state


def make_planning_env(num_movers: int = 3) -> gym.Env:
    return gym.make(
        'LongHorizonGlobalTrajectoryPlanningEnv-v0',
        layout_tiles=np.ones((4, 4)),
        num_movers=num_movers,
        show_2D_plot=False,
        render_mode=None,
        num_cycles=10,
    ).unwrapped


def smooth_actions(env: gym.Env, num: int, seed: int = 0) -> list[np.ndarray]:
    rng = np.random.default_rng(seed)
    actions, action = [], np.zeros(env.action_space.shape)
    for _ in range(num):
        action = np.clip(0.8 * action + rng.normal(scale=1.0, size=action.shape), -2.0, 2.0)
        actions.append(action.copy())
    return actions


@pytest.fixture
def no_viewer(monkeypatch):
    """The environments without RL API render with a window; replace the viewer so that they run without a display."""

    class NoViewer:
        def __init__(self, *args, **kwargs):
            pass

        def render(self, *args, **kwargs):
            return None

        def reload_model(self, *args, **kwargs):
            pass

        def close(self):
            pass

    monkeypatch.setattr(magbotsim.basic_magbot_env.rendering, 'MujocoViewerCollection', NoViewer)


def test_round_trip_is_bit_exact(tmp_path):
    env = make_planning_env()
    env.reset(seed=1)
    with Recorder(env, tmp_path / 'run.npz', part_size=64) as rec:
        for action in smooth_actions(env, 15):
            env.step(action)
        live_last = get_state(env.model, env.data)
    rec_file = Recording(rec.path)
    assert rec_file.complete
    assert len(rec_file) == 15 * 10 + 1  # every cycle and the state at close
    assert np.array_equal(rec_file.state(-1), live_last)

    model = rec_file.model()
    data = mujoco.MjData(model)
    for i in range(len(rec_file) - 1):
        # a restored state reads back as the recorded one, bit for bit
        mujoco.mj_setState(model, data, rec_file.state(i), SPEC)
        assert np.array_equal(get_state(model, data), rec_file.state(i))
        # and stepping it gives the next recorded state
        mujoco.mj_step(model, data)
        next_data = mujoco.MjData(model)
        mujoco.mj_setState(model, next_data, rec_file.state(i + 1), SPEC)
        assert np.array_equal(get_state(model, data, PHYSICS), get_state(model, next_data, PHYSICS))
    env.close()


def test_restored_derived_quantities_equal_the_live_ones(tmp_path):
    env = make_planning_env()
    env.reset(seed=2)
    live = []
    with Recorder(env, tmp_path / 'run.npz') as rec:
        for action in smooth_actions(env, 10):
            env.step(action)
            # after mj_step, the derived quantities in data are those of the state the step started from, i.e. of the last
            # snapshot taken
            live.append((rec._num_snapshots - 1, env.data.xpos.copy(), env.data.qacc.copy(), env.data.actuator_force.copy(), env.data.ncon))
    rec_file = Recording(rec.path)
    for index, xpos, qacc, actuator_force, ncon in live:
        data = rec_file.snapshot(index)
        assert np.array_equal(data.xpos, xpos)
        assert np.array_equal(data.qacc, qacc)
        assert np.array_equal(data.actuator_force, actuator_force)
        assert data.ncon == ncon
    env.close()


def test_recording_does_not_change_the_simulation(tmp_path):
    states = []
    for record in (False, True):
        env = make_planning_env()
        env.reset(seed=3)
        env.rng_noise = np.random.default_rng(3)
        rec = Recorder(env, tmp_path / 'run.npz') if record else None
        run = []
        for action in smooth_actions(env, 20):
            _, _, terminated, truncated, _ = env.step(action)
            run.append(get_state(env.model, env.data))
            if terminated or truncated:
                env.reset(seed=4)
                run.append(get_state(env.model, env.data))
        if rec is not None:
            rec.close()
        states.append(run)
        env.close()
    assert len(states[0]) == len(states[1])
    for off, on in zip(*states, strict=True):
        assert np.array_equal(off, on)


def test_recording_off_changes_nothing():
    env = make_planning_env()
    assert env._recorder is None
    assert mujoco.get_mjcb_control() is None
    env.reset(seed=0)
    env.step(env.action_space.sample())
    assert mujoco.get_mjcb_control() is None
    env.close()


def test_single_agent_env_records_commands_and_events(tmp_path):
    env = gym.make('StateBasedPushBoxEnv-v0', render_mode=None).unwrapped
    env.reset(seed=0)
    with Recorder(env, tmp_path / 'push.npz') as rec:
        for episode in range(2):
            env.reset(seed=episode)
            for action in smooth_actions(env, 5, seed=episode):
                env.step(action)
    rec_file = Recording(rec.path)
    assert set(np.unique(rec_file.episode)) == {0, 1}
    assert list(rec_file.event_kind).count('reset') == 2
    assert 'action_requested' in rec_file.command_names
    assert 'action_applied' in rec_file.command_names
    requested = rec_file.command('action_requested')
    assert requested.shape == (len(rec_file), *env.action_space.shape)
    assert np.isnan(requested[0]).all()  # the snapshot of the reset, before any action
    assert not np.isnan(requested[-1]).any()
    assert rec_file.mover_qpos().shape == (len(rec_file), env.num_movers, 7)
    assert rec_file.env_class.endswith(':StateBasedPushBoxEnv')
    env.close()


def test_model_reloads_are_recorded_once_each(tmp_path):
    env = make_planning_env()
    env.reset(seed=0)
    with Recorder(env, tmp_path / 'run.npz', part_size=50) as rec:
        for seed in (0, 1, 0):
            env.reset(seed=seed)
            for action in smooth_actions(env, 3):
                env.step(action)
    rec_file = Recording(rec.path)
    assert rec_file.num_models == 2
    assert list(np.unique(rec_file.model_index)) == [0, 1]
    assert rec_file.env_params['num_movers'] == 3
    for k in range(rec_file.num_models):
        assert rec_file.model(k).nq == mujoco.MjModel.from_xml_string(str(rec_file._npz[f'model_{k:06d}_xml'])).nq
    env.close()


def test_multi_agent_env_records(tmp_path):
    env = BasicMagBotMultiAgentEnv(layout_tiles=np.ones((2, 2)), num_movers=2, render_mode=None)
    with Recorder(env, tmp_path / 'multi.npz', part_size=10) as rec:
        for _ in range(25):
            mujoco.mj_step(env.model, env.data)
    rec_file = Recording(rec.path)
    assert len(rec_file) == 26
    assert rec_file.mover_qpos().shape == (26, 2, 7)
    assert np.array_equal(rec_file.cycle[:-1], np.arange(25))


def test_6d_platform_magbots_record(tmp_path, no_viewer):
    from magbotsim.envs_without_rl_api.magbots.sixD_platform_example_env import SixDPlatformMagBotExampleEnv

    env = SixDPlatformMagBotExampleEnv()
    setposes = np.array([[0.56, 0.36, 0.24, 0.0, 0.0, 0.0], [1.32, 0.36, 0.2661825, 0.0, 0.0, np.deg2rad(-45.0)]])
    with Recorder(env, tmp_path / 'sixd.npz') as rec:
        env.step(platform_setposes=setposes.copy(), num_cycles=5)
    rec_file = Recording(rec.path)
    assert len(rec_file) == 6
    assert np.array_equal(rec_file.command('platform_setpose_requested')[0], setposes)
    assert rec_file.command('platform_mover_setpose').shape == (6, 2, 2, 7)
    assert rec_file.command('mover_pose_requested').shape == (6, env.num_movers, 7)
    assert not np.isnan(rec_file.command('mover_wrench_applied')[0]).any()
    env.close()


def test_gripper_magbots_record(tmp_path, no_viewer):
    from magbotsim import GripperMagBotsAPM4330Params
    from magbotsim.envs_without_rl_api.magbots.gripper_example_env import GripperMagBotExampleEnv

    env = GripperMagBotExampleEnv()
    params = GripperMagBotsAPM4330Params()
    z = (params.z_p_max - 0.01 - params.z_p_min) / 2 + params.z_p_min + params.n + 0.001
    setposes = np.array([[0.56, 0.36, z, 0, 0, 0, 0.0], [1.52, 0.48, z, 0, 0, 0, 0.0]])
    with Recorder(env, tmp_path / 'gripper.npz') as rec:
        env.step(gripper_setposes=setposes.copy(), single_track=np.array([False, True]), num_cycles=5)
    rec_file = Recording(rec.path)
    assert np.array_equal(rec_file.command('gripper_setpose_requested')[0], setposes)
    assert rec_file.command('gripper_mover_setpose').shape == (len(rec_file), 2, 3, 6)
    assert rec_file.command('mover_pose_requested').shape == (len(rec_file), env.num_movers, 7)
    env.close()


def gripper_setposes(finger_distance: float = 0.0) -> np.ndarray:
    from magbotsim import GripperMagBotsAPM4330Params

    params = GripperMagBotsAPM4330Params()
    z = (params.z_p_max - 0.01 - params.z_p_min) / 2 + params.z_p_min + params.n + 0.001
    return np.array([[0.56, 0.36, z, 0, 0, 0, finger_distance], [1.52, 0.48, z, 0, 0, 0, finger_distance]])


def test_gripper_single_track_is_recorded_per_cycle(tmp_path, no_viewer):
    from magbotsim.envs_without_rl_api.magbots.gripper_example_env import GripperMagBotExampleEnv

    env = GripperMagBotExampleEnv()
    setposes = gripper_setposes()
    with Recorder(env, tmp_path / 'gripper.npz') as rec:
        env.step(gripper_setposes=setposes.copy(), single_track=np.array([False, True]), num_cycles=5)
        env.step(gripper_setposes=setposes.copy(), single_track=True, num_cycles=5)
        env.step(gripper_setposes=setposes.copy(), single_track=np.array([False, False]), num_cycles=5)
    rec_file = Recording(rec.path)
    single_track = rec_file.command('gripper_single_track')
    assert single_track.shape == (len(rec_file), 2)
    assert np.array_equal(single_track[:5], [[0, 1]] * 5)
    assert np.array_equal(single_track[5:10], [[1, 1]] * 5)
    assert np.array_equal(single_track[10:15], [[0, 0]] * 5)
    # the mode the mover poses were computed in: in single-track mode, mover 2 stands closer to the platform's track
    mover_setpose = rec_file.command('gripper_mover_setpose')
    gap = np.abs(mover_setpose[:, 0, 2, 1] - (mover_setpose[:, 0, 0, 1] + mover_setpose[:, 0, 1, 1]) / 2)
    assert np.all(gap[5:10] < gap[:5])
    assert np.allclose(gap[10:15], gap[:5])
    env.close()


def test_gripper_mover_yaw_is_the_continuous_finger_drive(tmp_path, no_viewer):
    from magbotsim.envs_without_rl_api.magbots.gripper_example_env import GripperMagBotExampleEnv

    env = GripperMagBotExampleEnv()
    gripper = env.magbots
    setposes = gripper_setposes(finger_distance=0.01)
    setposes[:, 5] = np.deg2rad(20.0)
    with Recorder(env, tmp_path / 'gripper.npz') as rec:
        env.step(gripper_setposes=setposes.copy(), single_track=False, num_cycles=400)
    rec_file = Recording(rec.path)
    yaw_requested = rec_file.command('gripper_mover_setpose')[0, :, 2, 5]
    finger_angle = gripper.finger_distance_to_angle(setposes[:, 6])
    # mover 2's c-rotation is the finger angle through the ratio s_m2, plus the gripper's a- and c-rotation, unwrapped
    expected = gripper.magbot_params.s_m2 * finger_angle + setposes[:, 3] + setposes[:, 5]
    assert np.allclose(yaw_requested, expected)
    assert np.all(yaw_requested < -15 * np.pi)
    # the mover turns towards it through many turns: its yaw, unwrapped over the snapshots, passes -2 pi
    quat = rec_file.mover_qpos()[:, 2, 3:]
    yaw = np.unwrap(np.arctan2(2 * (quat[:, 0] * quat[:, 3] + quat[:, 1] * quat[:, 2]), 1 - 2 * (quat[:, 2] ** 2 + quat[:, 3] ** 2)))
    assert yaw[-1] < -2 * np.pi
    env.close()


def test_rate_option(tmp_path):
    env = BasicMagBotEnv(layout_tiles=np.ones((2, 2)), num_movers=1, render_mode=None)
    with Recorder(env, tmp_path / 'rate.npz', every_n_cycles=5) as rec:
        for _ in range(50):
            mujoco.mj_step(env.model, env.data)
    rec_file = Recording(rec.path)
    assert rec_file.every_n_cycles == 5
    assert np.array_equal(rec_file.cycle[:-1], np.arange(0, 50, 5))
    with pytest.raises(ValueError):
        Recorder(env, tmp_path / 'bad.npz', every_n_cycles=0)


def test_index_at_refuses_a_time_that_restarts_within_an_episode(tmp_path):
    env = BasicMagBotEnv(layout_tiles=np.ones((2, 2)), num_movers=1, render_mode=None)
    with Recorder(env, tmp_path / 'restart.npz') as rec:
        for _ in range(10):
            mujoco.mj_step(env.model, env.data)
    rec_file = Recording(rec.path)
    assert rec_file.time[rec_file.index_at(rec_file.time[5])] == rec_file.time[5]

    with Recorder(env, tmp_path / 'restart.npz') as rec:
        for _ in range(10):
            mujoco.mj_step(env.model, env.data)
        # an environment without a single-agent reset() restarts the time within the episode
        mujoco.mj_resetData(env.model, env.data)
        for _ in range(3):
            mujoco.mj_step(env.model, env.data)
    rec_file = Recording(rec.path)
    assert np.unique(rec_file.episode).tolist() == [0]
    with pytest.raises(ValueError, match='restarts'):
        rec_file.index_at(rec_file.time[5])
    env.close()


def test_an_unclosed_recording_is_readable_at_any_moment(tmp_path):
    env = BasicMagBotEnv(layout_tiles=np.ones((2, 2)), num_movers=1, render_mode=None)
    rec = Recorder(env, tmp_path / 'run.npz', part_size=10)
    copies = {}
    for step in range(1, 60):
        mujoco.mj_step(env.model, env.data)
        if step % 7 == 0:  # moments that are not right after a part is written
            copies[step] = tmp_path / f'unclosed_{step}.npz'
            shutil.copy(rec.path, copies[step])
    rec.close()
    full = Recording(rec.path).states()

    for step, unclosed in copies.items():
        with pytest.raises(RecordingIncompleteError):
            Recording(unclosed)
        partial = Recording(unclosed, allow_incomplete=True)
        assert not partial.complete
        # a part is written when the snapshot after it is taken: every complete part is read
        assert len(partial) == 10 * ((step - 1) // 10)
        if len(partial):
            assert np.array_equal(partial.states(), full[: len(partial)])


def test_a_truncated_recording_fails_loudly_or_reads_its_complete_parts(tmp_path):
    env = BasicMagBotEnv(layout_tiles=np.ones((2, 2)), num_movers=1, render_mode=None)
    with Recorder(env, tmp_path / 'run.npz', part_size=10) as rec:
        for _ in range(55):
            mujoco.mj_step(env.model, env.data)
    full = Recording(rec.path).states()
    content = rec.path.read_bytes()
    truncated = tmp_path / 'truncated.npz'
    for cut in np.linspace(0, len(content) - 1, 23).astype(int):
        truncated.write_bytes(content[:cut])
        try:
            whole = Recording(truncated)
        except RecordingError:
            pass
        else:
            # cut within the ZIP directory, after every array: the recording is whole
            assert whole.complete
            assert np.array_equal(whole.states(), full)
            continue
        try:
            partial = Recording(truncated, allow_incomplete=True)
        except RecordingError:
            continue  # cut within the header or the model
        assert len(partial) % 10 == 0
        if len(partial):
            assert np.array_equal(partial.states(), full[: len(partial)])


def test_an_incomplete_recording_names_only_the_commands_it_reads(tmp_path):
    env = BasicMagBotEnv(layout_tiles=np.ones((2, 2)), num_movers=1, render_mode=None)
    with Recorder(env, tmp_path / 'run.npz', part_size=10) as rec:
        for step in range(25):
            if step == 12:  # a command first given in the second part
                rec.command('setpoint', [1.0, 2.0])
            mujoco.mj_step(env.model, env.data)
    content = rec.path.read_bytes()
    truncated = tmp_path / 'truncated.npz'
    cut = content.find(b'part_000001_cmd_setpoint')
    # a cut at the end of every array of the second part: its command array may be complete while the part is not
    while (cut := content.find(b'PK\x03\x04', cut + 1)) != -1:
        truncated.write_bytes(content[:cut])
        partial = Recording(truncated, allow_incomplete=True)
        assert len(partial) in (10, 20, 26)
        if len(partial) == 10:
            assert partial.command_names == []
        else:
            assert partial.command('setpoint').shape == (len(partial), 2)


def test_a_failed_write_raises(tmp_path, monkeypatch):
    env = make_planning_env()
    env.reset(seed=0)
    rec = Recorder(env, tmp_path / 'run.npz', part_size=5)

    def fail(*args, **kwargs):
        raise OSError('disk full')

    monkeypatch.setattr(recording, '_write_member', fail)
    with pytest.raises(RecordingError) as excinfo:
        for action in smooth_actions(env, 3):
            env.step(action)
        rec.close()
    assert isinstance(excinfo.value.__cause__, OSError)
    monkeypatch.undo()
    with pytest.raises(RecordingError):
        env.close()
    assert mujoco.get_mjcb_control() is None
    with pytest.raises(RecordingIncompleteError):
        Recording(rec.path)


def test_another_control_callback_is_not_replaced(tmp_path):
    env = BasicMagBotEnv(layout_tiles=np.ones((2, 2)), num_movers=1, render_mode=None)
    mujoco.set_mjcb_control(recording._CALLBACK_TYPE(lambda m, d: None))
    try:
        with pytest.raises(RecordingError):
            Recorder(env, tmp_path / 'run.npz')
    finally:
        mujoco.set_mjcb_control(None)


def test_a_callback_replaced_during_the_recording_fails_it(tmp_path):
    env = BasicMagBotEnv(layout_tiles=np.ones((2, 2)), num_movers=1, render_mode=None)
    rec = Recorder(env, tmp_path / 'run.npz')
    mujoco.mj_step(env.model, env.data)
    foreign = recording._CALLBACK_TYPE(lambda m, d: None)
    mujoco.set_mjcb_control(foreign)
    try:
        mujoco.mj_step(env.model, env.data)
        with pytest.raises(RecordingError, match='replaced'):
            rec.event('reset')
        with pytest.raises(RecordingError, match='failed'):
            rec.close()
        assert mujoco.get_mjcb_control() is foreign
    finally:
        mujoco.set_mjcb_control(None)
    with pytest.raises(RecordingError):
        Recording(rec.path)


def test_a_callback_replaced_and_restored_during_the_recording_fails_it(tmp_path):
    env = BasicMagBotEnv(layout_tiles=np.ones((2, 2)), num_movers=1, render_mode=None)
    rec = Recorder(env, tmp_path / 'run.npz')
    mujoco.mj_step(env.model, env.data)
    saved = mujoco.get_mjcb_control()
    mujoco.set_mjcb_control(recording._CALLBACK_TYPE(lambda m, d: None))
    try:
        mujoco.mj_step(env.model, env.data, nstep=10)
    finally:
        mujoco.set_mjcb_control(saved)
    mujoco.mj_step(env.model, env.data)
    with pytest.raises(RecordingError, match='failed') as failed:
        rec.close()
    assert 'jumped' in str(failed.value.__cause__)
    with pytest.raises(RecordingError):
        Recording(rec.path)


def test_memory_is_bounded_by_one_part(tmp_path):
    env = BasicMagBotEnv(layout_tiles=np.ones((2, 2)), num_movers=1, render_mode=None)
    num_cycles, part_size = 50_000, 1000
    state_size = mujoco.mj_stateSize(env.model, SPEC)
    rec = Recorder(env, tmp_path / 'long.npz', part_size=part_size)
    tracemalloc.start()
    for _ in range(num_cycles):
        mujoco.mj_step(env.model, env.data)
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    rec.close()
    held_if_unbounded = num_cycles * state_size * 8
    assert peak < held_if_unbounded / 10
    assert len(Recording(rec.path)) == num_cycles + 1


def test_documented_example(tmp_path):
    # the example of docs/examples_tutorials/recording.rst, on a shorter run
    env = make_planning_env()
    env.reset(seed=0)
    with Recorder(env, tmp_path / 'run.npz'):
        for action in smooth_actions(env, 10):
            env.step(action)
    run = Recording(tmp_path / 'run.npz')
    qpos = run.mover_qpos()
    height = qpos[:, :, 2]
    distance_01 = np.linalg.norm(qpos[:, 0, :2] - qpos[:, 1, :2], axis=1)
    i = int(np.argmin(distance_01))
    data = run.snapshot(i)
    model = run.model(run.model_index[i])
    contacts = [(model.geom(c.geom1).name, model.geom(c.geom2).name, c.dist) for c in data.contact[: data.ncon]]
    assert height.shape == (len(run), 3)
    assert np.all(np.isfinite(distance_01))
    assert isinstance(contacts, list)
    env.close()
