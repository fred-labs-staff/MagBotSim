##########################################################
# Copyright (c) 2026 Bielefeld University                #
##########################################################

import ctypes
import functools
import datetime
import hashlib
import inspect
import json
import logging
import os
import tempfile
import time
import zipfile
from pathlib import Path
from typing import Any

import mujoco
import numpy as np

import magbotsim

FORMAT_NAME = 'magbotsim-recording'
FORMAT_VERSION = 1
STATE_SPEC = mujoco.mjtState.mjSTATE_INTEGRATION

_LOGGER = logging.getLogger(__name__)


class RecordingError(RuntimeError):
    """Raised when a recording cannot be written, or when a recording file cannot be read as it is."""


class RecordingIncompleteError(RecordingError):
    """Raised when a recording file was not closed, i.e. its run ended before the recording did."""


def _to_json(value: Any) -> Any:
    """Convert a value to something ``json.dumps`` accepts: NumPy arrays and scalars as lists and numbers, other objects
    as their ``repr``.
    """
    if isinstance(value, dict):
        return {str(k): _to_json(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [_to_json(v) for v in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if value is None or isinstance(value, bool | int | float | str):
        return value
    return repr(value)


def _write_member(zf: zipfile.ZipFile, name: str, value: Any) -> None:
    """Write one array into an open ZIP file as ``<name>.npy``, as ``numpy.savez_compressed()`` does."""
    arr = np.asanyarray(value)
    if arr.dtype == object:
        raise RecordingError(f'array {name!r} has dtype object, which a recording does not store')
    with zf.open(f'{name}.npy', 'w', force_zip64=True) as fh:
        np.lib.format.write_array(fh, arr, allow_pickle=False)


# The recorders whose environments are recorded at the moment, and the MuJoCo control callback that serves them.
# The callback is a ctypes function: a Python callable set with ``mujoco.set_mjcb_control`` makes MuJoCo's model compiler
# fail, because it is also called for the compiler's internal ``MjData``, which has no Python object.
_ACTIVE_RECORDERS: list['Recorder'] = []
_CALLBACK_TYPE = ctypes.CFUNCTYPE(None, ctypes.c_void_p, ctypes.c_void_p)


def _mjcb_control(model_ptr: int, data_ptr: int) -> None:
    for recorder in _ACTIVE_RECORDERS:
        if recorder._data_address() == data_ptr:
            recorder._on_evaluation()


_MJCB_CONTROL = _CALLBACK_TYPE(_mjcb_control)


def _install_callback() -> None:
    current = mujoco.get_mjcb_control()
    if current is None:
        mujoco.set_mjcb_control(_MJCB_CONTROL)
    elif current is not _MJCB_CONTROL:
        raise RecordingError('another MuJoCo control callback (mjcb_control) is set; a recording needs it and does not replace it')


def _uninstall_callback() -> None:
    if mujoco.get_mjcb_control() is _MJCB_CONTROL:
        mujoco.set_mjcb_control(None)


class Recorder:
    """Record a run of a MagBotSim environment into one file: the model, the MuJoCo integration state of every control cycle,
    the commands as requested and applied, and the events the environment detected (see :ref:`recording` for the format).

    Recording starts when the recorder is created and ends with ``close()``, ``env.close()``, or the end of a ``with`` block.
    It works for every environment based on ``BasicMagBotEnv`` without a change to the environment: the snapshots are taken in
    MuJoCo's control callback, which MuJoCo calls in every ``mj_step()`` and ``mj_forward()`` of the environment's ``data``.
    Recording only reads the simulation and never changes it.

    :param env: the environment to record (a Gymnasium wrapper is unwrapped)
    :param path: the file to write, defaults to None, i.e. ``<EnvClass>_<UTC time>.npz`` in the current directory. The path
        used is ``recorder.path``.
    :param every_n_cycles: record every n-th control cycle, defaults to 1 (every cycle)
    :param part_size: the number of snapshots held in memory before they are written as one part of the file, defaults to
        1000. It bounds the memory a long run needs.
    """

    #: the file is closed and reopened after a part at most this often [s of wall time], so that it is a valid ZIP file
    #: if the run ends without closing the recording; reopening reads the file's whole directory, so doing it after every part
    #: would make a long run slow
    checkpoint_interval_s = 10.0

    def __init__(self, env: Any, path: str | os.PathLike | None = None, every_n_cycles: int = 1, part_size: int = 1000) -> None:
        env = getattr(env, 'unwrapped', env)
        if not isinstance(env, magbotsim.BasicMagBotEnv):
            raise TypeError(f'a Recorder records an environment based on BasicMagBotEnv, not {type(env).__name__}')
        if env._recorder is not None:
            raise RecordingError('this environment is already being recorded')
        if int(every_n_cycles) < 1:
            raise ValueError('every_n_cycles must be at least 1')
        if int(part_size) < 1:
            raise ValueError('part_size must be at least 1')

        self.env = env
        self.every_n_cycles = int(every_n_cycles)
        self.part_size = int(part_size)
        if path is None:
            stamp = datetime.datetime.now(datetime.UTC).strftime('%Y%m%dT%H%M%SZ')
            path = Path.cwd() / f'{type(env).__name__}_{stamp}.npz'
        self.path = Path(path)
        self.closed = False
        self._last_checkpoint = time.monotonic()

        self._error: BaseException | None = None
        self._hooked: list[Any] = []
        self._num_parts = 0
        self._num_snapshots = 0
        self._num_cycles = 0
        self._episode = 0
        self._models: dict[str, int] = {}
        self._model_index = -1
        self._model_address = None
        self._data_address_seen = None
        self._commands: dict[str, np.ndarray] = {}
        self._events: list[tuple[float, str, int, str]] = []
        self._part_rows = 0
        self._part_state: np.ndarray | None = None
        self._part_time = np.empty((self.part_size,))
        self._part_cycle = np.empty((self.part_size,), dtype=np.int64)
        self._part_episode = np.empty((self.part_size,), dtype=np.int64)
        self._part_commands: dict[str, np.ndarray] = {}

        self._zip = zipfile.ZipFile(self.path, 'w', zipfile.ZIP_DEFLATED)
        try:
            self._write_header()
            self._new_model()
            self._reopen()
            _install_callback()
        except BaseException:
            self._zip.close()
            raise
        _ACTIVE_RECORDERS.append(self)
        env._recorder = self
        self._attach_hooks()
        _LOGGER.info(f'Recording {type(env).__name__} to {self.path}')

    def __enter__(self) -> 'Recorder':
        """Return the recorder, which records until the end of the ``with`` block."""
        return self

    def __exit__(self, *exc_info: Any) -> None:
        """Close the recording at the end of the ``with`` block."""
        self.close()

    def __repr__(self) -> str:
        """Name the environment, the file, and the number of snapshots."""
        state = 'closed' if self.closed else 'recording'
        return f'Recorder({type(self.env).__name__}, path={str(self.path)!r}, {state}, {self._num_snapshots} snapshots)'

    ###################################################
    # Hooks called by MagBotSim                       #
    ###################################################

    def command(self, name: str, value: Any, index: int | None = None, count: int | None = None) -> None:
        """Set a command. It is stored with every snapshot from now on until it is set again, a reset, or a new model.

        :param name: the name of the command array
        :param value: the value
        :param index: if given, the value is the entry ``index`` of a command array of ``count`` entries, e.g. one mover's
            requested pose in an array of all movers; entries not set are NaN
        :param count: the number of entries, required with ``index``
        """
        if self._error is not None or self.closed:
            self.raise_if_failed()
        if index is None:
            self._commands[name] = np.array(value, dtype=np.float64)
            return
        current = self._commands.get(name)
        if current is None or current.shape[0] != count or current.shape[1:] != np.shape(value):
            current = np.full((count, *np.shape(value)), np.nan)
            self._commands[name] = current
        current[index] = value

    def mover_command(self, controller: Any, name: str, value: Any) -> None:
        """Set one mover's entry of a command array of all movers, e.g. the pose requested from its impedance controller.

        :param controller: an object with the attribute ``mover_joint_name``, e.g. a ``MoverImpedanceController``
        :param name: the name of the command array
        :param value: the mover's value
        """
        self.command(name, value, index=self._mover_index[controller.mover_joint_name], count=len(self._mover_index))

    def event(self, kind: str, **info: Any) -> None:
        """Record an event at the current simulation time.

        :param kind: the kind of the event, e.g. ``'reset'``
        :param info: details of the event, stored as JSON
        """
        self.raise_if_failed()
        if kind == 'reset':
            if self._num_snapshots > 0:
                self._episode += 1
            self._commands = {}
        self._events.append((float(self.env.data.time), kind, self._num_snapshots, json.dumps(_to_json(info))))

    def raise_if_failed(self) -> None:
        """Raise the error that made the recording fail, if any, e.g. a failed write."""
        if self._error is not None:
            raise RecordingError(f'recording to {self.path} failed; the file is incomplete') from self._error
        if self.closed:
            raise RecordingError(f'recording to {self.path} is closed')

    ###################################################
    # Closing                                         #
    ###################################################

    def close(self) -> None:
        """Add the current state as the last snapshot, write what is left, and close the file. Closing twice does nothing.
        If the recording failed, the error is raised and the file stays incomplete.
        """
        if self.closed:
            return
        self._detach()
        if self._error is not None:
            self._zip.close()
            self.closed = True
            raise RecordingError(f'recording to {self.path} failed; the file is incomplete') from self._error
        try:
            if self._data_address() != self._data_address_seen:
                self._switch_model()
            self._take_snapshot()
            self._flush()
            _write_member(
                self._zip,
                'end',
                json.dumps({'num_parts': self._num_parts, 'num_snapshots': self._num_snapshots, 'num_models': len(self._models)}),
            )
        finally:
            self._zip.close()
            self.closed = True

    def _detach(self) -> None:
        if self in _ACTIVE_RECORDERS:
            _ACTIVE_RECORDERS.remove(self)
        if not _ACTIVE_RECORDERS:
            _uninstall_callback()
        if self.env._recorder is self:
            self.env._recorder = None
        for obj in self._hooked:
            if obj._recorder is self:
                obj._recorder = None
        self._hooked = []

    ###################################################
    # Snapshots                                       #
    ###################################################

    def _data_address(self) -> int:
        return self.env.data._address

    def _on_evaluation(self) -> None:
        """Called by MuJoCo's control callback for the environment's data. Exceptions cannot leave a ctypes callback, so an
        error is kept and raised by the next call of a hook or ``close()``.
        """
        if self._error is not None:
            return
        try:
            if self._data_address() != self._data_address_seen:
                self._switch_model()
            if self._num_cycles % self.every_n_cycles == 0:
                self._take_snapshot()
            self._num_cycles += 1
        except BaseException as e:
            self._error = e

    def _take_snapshot(self) -> None:
        for name, value in self._commands.items():
            column = self._part_commands.get(name)
            if column is not None and column.shape[1:] != value.shape:
                self._flush()
                break
        if self._part_rows == self.part_size:
            self._flush()
        row = self._part_rows
        mujoco.mj_getState(self.env.model, self.env.data, self._part_state[row], STATE_SPEC)
        self._part_time[row] = self.env.data.time
        self._part_cycle[row] = self._num_cycles
        self._part_episode[row] = self._episode
        for name, value in self._commands.items():
            column = self._part_commands.get(name)
            if column is None:
                column = np.full((self.part_size, *value.shape), np.nan)
                self._part_commands[name] = column
            column[row] = value
        for name, column in self._part_commands.items():
            if name not in self._commands:
                column[row] = np.nan
        self._part_rows += 1
        self._num_snapshots += 1

    def _flush(self) -> None:
        """Write the snapshots and events held in memory as one part. The file is reopened, so that it is a valid ZIP file
        with the parts written so far, if ``checkpoint_interval_s`` has passed since it was last reopened.
        """
        n = self._part_rows
        if n == 0 and not self._events:
            return
        prefix = f'part_{self._num_parts:06d}'
        _write_member(self._zip, f'{prefix}_model', np.int64(self._model_index))
        _write_member(self._zip, f'{prefix}_time', self._part_time[:n])
        _write_member(self._zip, f'{prefix}_cycle', self._part_cycle[:n])
        _write_member(self._zip, f'{prefix}_episode', self._part_episode[:n])
        _write_member(self._zip, f'{prefix}_state', self._part_state[:n])
        for name, column in self._part_commands.items():
            _write_member(self._zip, f'{prefix}_cmd_{name}', column[:n])
        events = self._events
        _write_member(self._zip, f'{prefix}_event_time', np.array([e[0] for e in events], dtype=np.float64))
        _write_member(self._zip, f'{prefix}_event_kind', np.array([e[1] for e in events], dtype=np.str_))
        _write_member(self._zip, f'{prefix}_event_snapshot', np.array([e[2] for e in events], dtype=np.int64))
        _write_member(self._zip, f'{prefix}_event_info', np.array([e[3] for e in events], dtype=np.str_))
        self._num_parts += 1
        self._part_rows = 0
        self._part_commands = {}
        self._events = []
        if time.monotonic() - self._last_checkpoint >= self.checkpoint_interval_s:
            self._reopen()

    def _reopen(self) -> None:
        self._last_checkpoint = time.monotonic()
        self._zip.close()
        self._zip = zipfile.ZipFile(self.path, 'a', zipfile.ZIP_DEFLATED)

    ###################################################
    # Models                                          #
    ###################################################

    def _switch_model(self) -> None:
        self._flush()
        self._commands = {}
        self._new_model()
        self._attach_hooks()

    def _new_model(self) -> None:
        model = self.env.model
        if model.opt.integrator == mujoco.mjtIntegrator.mjINT_RK4:
            raise RecordingError('the RK4 integrator evaluates the dynamics four times per step, which a recording does not support')
        mjb = np.zeros(mujoco.mj_sizeModel(model), dtype=np.uint8)
        mujoco.mj_saveModel(model, None, mjb)
        key = hashlib.sha256(mjb.tobytes()).hexdigest()
        self._data_address_seen = self._data_address()
        self._mover_index = {name: i for i, name in enumerate(self.env.mover_joint_names)}
        state_size = mujoco.mj_stateSize(model, STATE_SPEC)
        self._part_state = np.empty((self.part_size, state_size))
        if key in self._models:
            self._model_index = self._models[key]
        else:
            k = len(self._models)
            self._models[key] = k
            self._model_index = k
            xml, xml_error = self._model_xml(model)
            mover_body_ids = [model.joint(name).bodyid[0] for name in self.env.mover_joint_names]
            prefix = f'model_{k:06d}'
            _write_member(self._zip, f'{prefix}_mjb', mjb)
            _write_member(self._zip, f'{prefix}_xml', np.str_(xml))
            _write_member(self._zip, f'{prefix}_xml_error', np.str_(xml_error))
            _write_member(self._zip, f'{prefix}_nq', np.int64(model.nq))
            _write_member(self._zip, f'{prefix}_nv', np.int64(model.nv))
            _write_member(self._zip, f'{prefix}_state_size', np.int64(state_size))
            _write_member(self._zip, f'{prefix}_mover_names', np.array([model.body(i).name for i in mover_body_ids], dtype=np.str_))
            _write_member(
                self._zip,
                f'{prefix}_mover_qposadr',
                np.array([model.joint(name).qposadr[0] for name in self.env.mover_joint_names], dtype=np.int64),
            )
            _write_member(
                self._zip,
                f'{prefix}_mover_dofadr',
                np.array([model.joint(name).dofadr[0] for name in self.env.mover_joint_names], dtype=np.int64),
            )
        self._events.append((float(self.env.data.time), 'model', self._num_snapshots, json.dumps({'model': self._model_index})))

    @staticmethod
    def _model_xml(model: mujoco.MjModel) -> tuple[str, str]:
        """Save the model as MJCF. MuJoCo can do so only for the model it compiled last; otherwise the reason is returned."""
        with tempfile.TemporaryDirectory() as tmp:
            xml_path = os.path.join(tmp, 'model.xml')
            try:
                mujoco.mj_saveLastXML(xml_path, model)
            except Exception as e:
                return '', str(e)
            with open(xml_path) as fh:
                return fh.read(), ''

    ###################################################
    # Header and hooks                                #
    ###################################################

    def _write_header(self) -> None:
        env_class = f'{type(self.env).__module__}:{type(self.env).__qualname__}'
        _write_member(self._zip, 'format', np.str_(FORMAT_NAME))
        _write_member(self._zip, 'format_version', np.int64(FORMAT_VERSION))
        _write_member(self._zip, 'magbotsim_version', np.str_(magbotsim.__version__))
        _write_member(self._zip, 'mujoco_version', np.str_(mujoco.__version__))
        _write_member(self._zip, 'state_spec', np.int64(STATE_SPEC))
        _write_member(self._zip, 'every_n_cycles', np.int64(self.every_n_cycles))
        _write_member(self._zip, 'env_class', np.str_(env_class))
        _write_member(self._zip, 'env_params', np.str_(json.dumps(_to_json(self._env_params()))))

    def _env_params(self) -> dict[str, Any]:
        args, kwargs = getattr(self.env, '_init_arguments', ((), {}))
        try:
            bound = inspect.signature(type(self.env).__init__).bind(self.env, *args, **kwargs)
        except TypeError:
            return {'args': list(args), **kwargs}
        params = dict(bound.arguments)
        params.pop(next(iter(params)))  # self
        return params

    def _attach_hooks(self) -> None:
        """Connect the impedance controllers and MagBots the environment holds as attributes (directly or in a list) to this
        recorder, so that they record their commands.
        """
        hookable = (magbotsim.MoverImpedanceController, magbotsim.SixDPlatformMagBotsAPM4330, magbotsim.GripperMagBotsAPM4330)
        for value in list(vars(self.env).values()):
            for obj in value if isinstance(value, list | tuple) else [value]:
                if isinstance(obj, hookable) and obj._recorder is None:
                    obj._recorder = self
                    self._hooked.append(obj)


def records_collision(kind: str):
    """Decorate a collision check of ``BasicMagBotEnv`` so that a collision it detects in the current state (no ``mover_qpos``
    given) is recorded as an event of ``kind`` while the environment is recorded. The check's result is not changed.
    """

    def decorator(check):
        @functools.wraps(check)
        def wrapper(self, *args, **kwargs):
            result = check(self, *args, **kwargs)
            recorder = self._recorder
            if recorder is not None:
                mover_qpos = kwargs.get('mover_qpos', args[3] if len(args) > 3 else None)
                if mover_qpos is None and np.any(result):
                    mover_names = kwargs.get('mover_names', args[0] if args else None)
                    if np.ndim(result) > 0 and mover_names is not None:
                        recorder.event(kind, movers=[mover_names[i] for i in np.flatnonzero(result)])
                    else:
                        recorder.event(kind, movers=list(mover_names) if mover_names is not None else None)
            return result

        return wrapper

    return decorator
