##########################################################
# Copyright (c) 2026 Bielefeld University                #
##########################################################

import ctypes
import datetime
import functools
import hashlib
import inspect
import io
import json
import logging
import os
import struct
import tempfile
import zipfile
import zlib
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


def _callback_replaced() -> bool:
    return mujoco.get_mjcb_control() is not _MJCB_CONTROL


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
    :param every_n_cycles: record every n-th cycle, defaults to 1 (every cycle). Each evaluation of the environment's ``data``
        counts as a cycle: each control cycle and each ``mj_forward()`` the environment calls, e.g. at a reset.
    :param part_size: the number of snapshots held in memory before they are written as one part of the file, defaults to
        1000. It bounds the memory a long run needs.
    """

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

        self._error: BaseException | None = None
        self._hooked: list[Any] = []
        self._num_parts = 0
        self._num_snapshots = 0
        self._num_cycles = 0
        self._episode = 0
        self._models: dict[str, int] = {}
        self._model_index = -1
        self._data_address_seen = None
        self._last_time: float | None = None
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
        if self._error is not None or self.closed or _callback_replaced():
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
            self._last_time = None
            if self._num_snapshots > 0:
                self._episode += 1
            self._commands = {}
        self._events.append((float(self.env.data.time), kind, self._num_snapshots, json.dumps(_to_json(info))))

    def raise_if_failed(self) -> None:
        """Raise the error that made the recording fail, if any, e.g. a failed write or the control callback replaced."""
        self._check_callback()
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
        self._check_callback()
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

    def _check_callback(self) -> None:
        # Code that replaces MuJoCo's control callback during a run stops the snapshots; the recording then fails.
        if self._error is None and not self.closed and _callback_replaced():
            self._error = RecordingError('the MuJoCo control callback (mjcb_control) was replaced during the recording')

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
            self._check_time_is_continuous()
            if self._num_cycles % self.every_n_cycles == 0:
                self._take_snapshot()
            self._num_cycles += 1
        except BaseException as e:
            self._error = e

    def _check_time_is_continuous(self) -> None:
        # Every mj_step advances the time by one timestep and calls the callback once. A larger step forward means cycles
        # ran without the callback, e.g. while other code had replaced it and then restored it. A step back is a reset.
        time = float(self.env.data.time)
        last = self._last_time
        self._last_time = time
        if last is not None and time > last + 1.5 * self.env.model.opt.timestep:
            raise RecordingError(
                f'the simulation time jumped from {last} s to {time} s between two cycles: cycles ran without the '
                'recording, e.g. while the MuJoCo control callback (mjcb_control) was replaced'
            )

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
        """Write the snapshots and events held in memory as one part. Each array is complete on disk, with its size and
        checksum in its local ZIP header, once it is written, so a run that ends before ``close()`` leaves every part
        written before readable (see ``Recording``'s ``allow_incomplete``).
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

    ###################################################
    # Models                                          #
    ###################################################

    def _switch_model(self) -> None:
        self._last_time = None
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


# the last array of each group, written after the others: a group is complete if it is there
_LAST_HEADER_MEMBER = 'env_params'
_LAST_MODEL_MEMBER = 'mover_dofadr'
_LAST_PART_MEMBER = 'event_info'


class _LocalHeaderArchive:
    """The arrays of a recording that has no ZIP central directory, because its run ended before the recording was closed or
    the file was truncated. The arrays are found from their local ZIP headers, from the start of the file up to the first
    one that is not complete (missing bytes, a size or checksum that does not match).

    It offers ``files`` and ``archive[name]`` as ``numpy.load()`` does for a complete file.
    """

    def __init__(self, path: Path) -> None:
        self._path = path
        self._members: dict[str, tuple[int, int, int]] = {}
        size = os.path.getsize(path)
        with open(path, 'rb') as fh:
            pos = 0
            while pos + 30 <= size:
                fh.seek(pos)
                header = fh.read(30)
                signature, _, flags, method, _, _, crc, csize, usize, name_len, extra_len = struct.unpack('<4sHHHHHIIIHH', header)
                if signature != b'PK\x03\x04' or flags & 0x08 or method not in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED):
                    break
                try:
                    name = fh.read(name_len).decode('utf-8')
                except UnicodeDecodeError:
                    break
                usize, csize = self._zip64_sizes(fh.read(extra_len), usize, csize)
                data_offset = pos + 30 + name_len + extra_len
                if usize == 0 or data_offset + csize > size:
                    break
                try:
                    content = self._read(fh, data_offset, csize, method)
                except zlib.error:
                    break
                if len(content) != usize or zlib.crc32(content) != crc:
                    break
                self._members[name.removesuffix('.npy')] = (data_offset, csize, method)
                pos = data_offset + csize

    @staticmethod
    def _zip64_sizes(extra: bytes, usize: int, csize: int) -> tuple[int, int]:
        while len(extra) >= 4:
            tag, length = struct.unpack('<HH', extra[:4])
            if 4 + length > len(extra):
                break
            if tag == 1:
                values = list(struct.unpack(f'<{length // 8}Q', extra[4 : 4 + length - length % 8]))
                if usize == 0xFFFFFFFF and values:
                    usize = values.pop(0)
                if csize == 0xFFFFFFFF and values:
                    csize = values.pop(0)
            extra = extra[4 + length :]
        return usize, csize

    @staticmethod
    def _read(fh: Any, offset: int, csize: int, method: int) -> bytes:
        fh.seek(offset)
        raw = fh.read(csize)
        return zlib.decompress(raw, -15) if method == zipfile.ZIP_DEFLATED else raw

    @property
    def files(self) -> list[str]:
        """The names of the complete arrays."""
        return list(self._members)

    def __getitem__(self, name: str) -> np.ndarray:
        """Read one array."""
        offset, csize, method = self._members[name]
        with open(self._path, 'rb') as fh:
            content = self._read(fh, offset, csize, method)
        return np.lib.format.read_array(io.BytesIO(content), allow_pickle=False)


class Recording:
    """Read a recording written by :class:`Recorder` (see :ref:`recording` for the format). Only MagBotSim and its dependencies
    are needed; the environment is not built.

    The snapshots of all parts are numbered from 0 over the whole recording. ``snapshot(i)`` restores snapshot ``i`` into a
    ``MjData`` and calls ``mj_forward()``, so that every derived quantity (poses, contacts and their forces, sensor values,
    actuator forces) is that of the run. The time, episode, mover poses and velocities, and commands come directly, without
    restoring anything.

    :param path: the recording file
    :param allow_incomplete: whether to read a recording that was not closed or is truncated, defaults to False, i.e. such a
        recording raises a ``RecordingIncompleteError``. If True, every part written completely is read, whenever the run
        ended; the snapshots and events of the part being written are lost.
    :param model_source: ``'mjb'`` (default) to build each model exactly from MuJoCo's binary model, which requires the MuJoCo
        version that recorded it, or ``'xml'`` to build it from the saved MJCF, which other MuJoCo versions read but which does
        not rebuild the model bit for bit
    """

    def __init__(self, path: str | os.PathLike, allow_incomplete: bool = False, model_source: str = 'mjb') -> None:
        if model_source not in ('mjb', 'xml'):
            raise ValueError("model_source must be 'mjb' or 'xml'")
        self.path = Path(path)
        self.model_source = model_source
        if not self.path.is_file():
            raise FileNotFoundError(self.path)
        try:
            self._npz = np.load(self.path, allow_pickle=False)
        except (zipfile.BadZipFile, OSError, ValueError, EOFError):
            # no ZIP central directory: the run ended before the recording was closed, or the file was truncated
            self._npz = _LocalHeaderArchive(self.path)
        files = set(self._npz.files)
        if 'format' not in files or str(self._npz['format']) != FORMAT_NAME:
            raise RecordingError(f'{self.path} is not a MagBotSim recording, or it is truncated within its header')
        if _LAST_HEADER_MEMBER not in files:
            raise RecordingError(f'{self.path} is truncated within its header')
        self.format_version = int(self._npz['format_version'])
        if self.format_version > FORMAT_VERSION:
            raise RecordingError(
                f'{self.path} has format version {self.format_version}; this MagBotSim reads versions up to {FORMAT_VERSION}'
            )
        self.complete = 'end' in files
        if not self.complete and not allow_incomplete:
            raise RecordingIncompleteError(
                f'{self.path} was not closed (the run ended before the recording did) or is truncated. '
                'Pass allow_incomplete=True to read the parts written completely.'
            )

        #: the MagBotSim and MuJoCo versions that wrote the recording
        self.magbotsim_version = str(self._npz['magbotsim_version'])
        self.mujoco_version = str(self._npz['mujoco_version'])
        #: the environment's class, ``module:QualifiedName``, and the arguments it was constructed with
        self.env_class = str(self._npz['env_class'])
        self.env_params = json.loads(str(self._npz['env_params']))
        self.every_n_cycles = int(self._npz['every_n_cycles'])
        self.state_spec = int(self._npz['state_spec'])

        models = sorted({name[: len('model_000000')] for name in files if name.startswith('model_')})
        self.num_models = len([m for m in models if f'{m}_{_LAST_MODEL_MEMBER}' in files])
        parts = sorted({name[: len('part_000000')] for name in files if name.startswith('part_')})
        self._parts = [p for p in parts if f'{p}_{_LAST_PART_MEMBER}' in files and int(self._npz[f'{p}_model']) < self.num_models]
        if self.complete:
            end = json.loads(str(self._npz['end']))
            if end['num_parts'] != len(self._parts) or end['num_models'] != self.num_models:
                raise RecordingError(f'{self.path} does not hold the parts and models its end names')

        part_model = [int(self._npz[f'{p}_model']) for p in self._parts]
        part_sizes = [len(self._npz[f'{p}_time']) for p in self._parts]
        self._part_start = np.concatenate(([0], np.cumsum(part_sizes))).astype(np.int64)
        #: the model index of each snapshot
        self.model_index = np.repeat(np.array(part_model, dtype=np.int64), part_sizes)
        #: the simulation time [s], the cycle (see ``every_n_cycles`` of :class:`Recorder`), and the episode of each snapshot
        self.time = self._concat('time', np.float64)
        self.cycle = self._concat('cycle', np.int64)
        self.episode = self._concat('episode', np.int64)
        if self.complete and end['num_snapshots'] != len(self.time):
            raise RecordingError(f'{self.path} holds {len(self.time)} snapshots, but its end names {end["num_snapshots"]}')

        #: the events: their simulation time [s], kind, the index of the first snapshot after them, and their details
        self.event_time = self._concat('event_time', np.float64)
        self.event_kind = self._concat('event_kind', np.str_)
        self.event_snapshot = self._concat('event_snapshot', np.int64)
        self.event_info = [json.loads(s) for s in self._concat('event_info', np.str_)]

        #: the names of the command arrays of the parts read
        self.command_names = sorted({name.split('_cmd_', 1)[1] for p in self._parts for name in files if name.startswith(f'{p}_cmd_')})
        self._models: dict[int, mujoco.MjModel] = {}
        self._commands: dict[str, np.ndarray] = {}

    def __len__(self) -> int:
        """Return the number of snapshots."""
        return len(self.time)

    def __repr__(self) -> str:
        """Name the file, the environment, and the numbers of snapshots and episodes."""
        episodes = len(np.unique(self.episode))
        return f'Recording({str(self.path)!r}, {self.env_class}, {len(self)} snapshots, {episodes} episodes)'

    def _concat(self, name: str, dtype: Any) -> np.ndarray:
        arrays = [self._npz[f'{p}_{name}'] for p in self._parts]
        return np.concatenate(arrays).astype(dtype) if arrays else np.zeros((0,), dtype=dtype)

    def _part_of(self, index: int) -> tuple[str, int]:
        if not -len(self) <= index < len(self):
            raise IndexError(f'snapshot {index} is out of range; the recording has {len(self)}')
        index %= len(self)
        p = int(np.searchsorted(self._part_start, index, side='right')) - 1
        return self._parts[p], index - int(self._part_start[p])

    ###################################################
    # Models and snapshots                            #
    ###################################################

    def model(self, k: int = 0) -> mujoco.MjModel:
        """Build model ``k`` of the recording (built once, then cached).

        :param k: the model index, defaults to 0
        :return: the MuJoCo model
        """
        if k not in self._models:
            prefix = f'model_{k:06d}'
            if self.model_source == 'mjb':
                if self.mujoco_version != mujoco.__version__:
                    raise RecordingError(
                        f'{self.path} was recorded with MuJoCo {self.mujoco_version}, whose binary model MuJoCo {mujoco.__version__} '
                        "cannot read; use model_source='xml' to rebuild it from MJCF, which is not bit for bit"
                    )
                self._models[k] = self._model_from_mjb(self._npz[f'{prefix}_mjb'].tobytes())
            else:
                xml = str(self._npz[f'{prefix}_xml'])
                if not xml:
                    raise RecordingError(f'model {k} has no MJCF: {self._npz[f"{prefix}_xml_error"]}')
                self._models[k] = mujoco.MjModel.from_xml_string(xml)
        return self._models[k]

    @staticmethod
    def _model_from_mjb(content: bytes) -> mujoco.MjModel:
        with tempfile.TemporaryDirectory() as tmp:
            mjb_path = os.path.join(tmp, 'model.mjb')
            with open(mjb_path, 'wb') as fh:
                fh.write(content)
            return mujoco.MjModel.from_binary_path(mjb_path)

    def state(self, index: int) -> np.ndarray:
        """Return the recorded MuJoCo integration state of a snapshot (``mjSTATE_INTEGRATION``).

        :param index: the snapshot index
        :return: the state, a numpy array of shape (state_size,)
        """
        part, row = self._part_of(index)
        return self._npz[f'{part}_state'][row]

    def snapshot(self, index: int, data: mujoco.MjData | None = None) -> mujoco.MjData:
        """Restore a snapshot: ``mj_setState()`` with the recorded state, then ``mj_forward()``.

        :param index: the snapshot index
        :param data: an ``MjData`` of the snapshot's model to restore into, defaults to None, i.e. a new one
        :return: the restored ``MjData``; its model is ``recording.model(recording.model_index[index])``
        """
        model = self.model(int(self.model_index[index]))
        if data is None:
            data = mujoco.MjData(model)
        mujoco.mj_setState(model, data, self.state(index), self.state_spec)
        mujoco.mj_forward(model, data)
        return data

    def index_at(self, time: float, episode: int | None = None) -> int:
        """Return the index of the last snapshot at or before a simulation time.

        :param time: the simulation time [s]
        :param episode: the episode, required if the recording has more than one (the time restarts with each)
        :return: the snapshot index
        :raises ValueError: if the time restarts within the episode, e.g. when an environment without a single-agent
            ``reset()`` creates new ``data``; such a snapshot is selected by its index
        """
        indices = np.arange(len(self))
        if episode is None:
            if len(np.unique(self.episode)) > 1:
                raise ValueError('the recording has several episodes; name the episode')
        else:
            indices = indices[self.episode == episode]
        if np.any(np.diff(self.time[indices]) < 0):
            raise ValueError('the simulation time restarts within this episode; select the snapshot by its index')
        if len(indices) == 0 or self.time[indices[0]] > time:
            raise ValueError(f'no snapshot at or before t={time}')
        return int(indices[np.searchsorted(self.time[indices], time, side='right') - 1])

    def snapshot_at(self, time: float, episode: int | None = None, data: mujoco.MjData | None = None) -> mujoco.MjData:
        """Restore the last snapshot at or before a simulation time (see ``index_at()`` and ``snapshot()``)."""
        return self.snapshot(self.index_at(time, episode), data=data)

    ###################################################
    # Arrays without restoring                        #
    ###################################################

    def states(self) -> np.ndarray:
        """Return all recorded states, if all snapshots share one state size.

        :return: a numpy array of shape (num_snapshots, state_size)
        """
        sizes = {int(self._npz[f'model_{k:06d}_state_size']) for k in np.unique(self.model_index)}
        if len(sizes) > 1:
            raise RecordingError('the recording holds models with different state sizes; read state(i) per snapshot')
        return self._concat_rows('state')

    def _concat_rows(self, name: str) -> np.ndarray:
        arrays = [self._npz[f'{p}_{name}'] for p in self._parts]
        arrays = [a for a in arrays if len(a)]
        return np.concatenate(arrays) if arrays else np.zeros((0, 0))

    def _mover_columns(self, adr_name: str, width: int, offset_of: Any) -> np.ndarray:
        out = []
        for p in self._parts:
            states = self._npz[f'{p}_state']
            k = int(self._npz[f'{p}_model'])
            adr = self._npz[f'model_{k:06d}_mover_{adr_name}']
            cols = offset_of(k) + adr[:, None] + np.arange(width)[None, :]
            out.append(states[:, cols])
        return np.concatenate(out) if out else np.zeros((0, 0, width))

    def mover_qpos(self) -> np.ndarray:
        """Return the movers' poses of every snapshot.

        :return: a numpy array of shape (num_snapshots, num_movers, 7): x, y, z [m] and quaternion w, x, y, z
        """
        # the state starts with the time (1 value), then qpos (nq values), then qvel (nv values)
        return self._mover_columns('qposadr', 7, lambda k: 1)

    def mover_qvel(self) -> np.ndarray:
        """Return the movers' velocities of every snapshot.

        :return: a numpy array of shape (num_snapshots, num_movers, 6): linear [m/s] and angular [rad/s] velocity
        """
        return self._mover_columns('dofadr', 6, lambda k: 1 + int(self._npz[f'model_{k:06d}_nq']))

    def mover_names(self, k: int = 0) -> list[str]:
        """Return the names of the mover bodies of model ``k``, in the order of the mover arrays."""
        return [str(n) for n in self._npz[f'model_{k:06d}_mover_names']]

    def command(self, name: str) -> np.ndarray:
        """Return a command array over all snapshots, NaN where it was not given.

        :param name: the name of the command, one of ``command_names``
        :return: a numpy array of shape (num_snapshots, ...)
        """
        if name not in self.command_names:
            raise KeyError(f'the recording has no command {name!r}; it has {self.command_names}')
        if name not in self._commands:
            shapes = {self._npz[f'{p}_cmd_{name}'].shape[1:] for p in self._parts if f'{p}_cmd_{name}' in self._npz.files}
            if len(shapes) > 1:
                raise RecordingError(f'command {name!r} changes its shape within the recording: {sorted(shapes)}')
            shape = shapes.pop()
            out = []
            for p in self._parts:
                n = len(self._npz[f'{p}_time'])
                key = f'{p}_cmd_{name}'
                out.append(self._npz[key] if key in self._npz.files else np.full((n, *shape), np.nan))
            self._commands[name] = np.concatenate(out)
        return self._commands[name]
