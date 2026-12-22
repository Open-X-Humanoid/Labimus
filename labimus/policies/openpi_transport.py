"""Single-environment OpenPI wire client with explicit deadlines and contract checks."""
import math
import queue
import socket
import threading
import time

from openpi_client import msgpack_numpy
from websockets.sync.client import connect
from benchmark.configs.tianyi2_robot import (
    LEFT_ARM_JOINTS, LEFT_HAND_JOINTS, RIGHT_ARM_JOINTS, RIGHT_HAND_JOINTS,
)


def tianyi_metadata(variant='pi05', hand='h2'):
    from benchmark.configs.tianyi2_hands import hand_spec
    spec = hand_spec(hand)
    sizes = spec['group_sizes']
    return {
        'schema_version': 2 if hand == 'h3' else 1, 'embodiment': 'tianyi2',
        'model_family': 'pi05' if variant.startswith('pi05') else variant,
        'action_dim': spec['action_dim'], 'action_horizon': 50,
        'joint_order': [f'left_arm_{sizes["left_arm"]}', f'left_hand_{sizes["left_hand"]}',
                        f'right_arm_{sizes["right_arm"]}', f'right_hand_{sizes["right_hand"]}'],
        'joint_names': spec['joint_names'],
        'action_mode': 'absolute_joint_position', 'control_frequency_hz': 30,
    }


class TianyiWebsocketClient:
    def __init__(self, host, port, *, variant='pi05', connect_timeout=30., inference_timeout=120.,
                 ping_interval=20., ping_timeout=20., hand='h2'):
        for value in (connect_timeout, inference_timeout):
            if not math.isfinite(value) or value <= 0:
                raise ValueError('Timeouts must be finite and positive')
        if not host or not 1 <= int(port) <= 65535:
            raise ValueError('A host and valid TCP port are required')
        self._ws = None
        self._inference_timeout = inference_timeout
        uri = f'{host}:{port}' if host.startswith(('ws://', 'wss://')) else f'ws://{host}:{port}'
        deadline = time.monotonic() + connect_timeout
        try:
            self._ws = connect(uri, open_timeout=connect_timeout, close_timeout=1,
                               compression=None, max_size=16 * 1024 * 1024,
                               ping_interval=ping_interval, ping_timeout=ping_timeout)
            payload = self._ws.recv(timeout=max(0., deadline - time.monotonic()))
            if not isinstance(payload, bytes):
                raise ValueError('Expected binary OpenPI server metadata')
            self.metadata = msgpack_numpy.unpackb(payload)
            if not isinstance(self.metadata, dict):
                raise ValueError('Expected a server metadata dictionary')
            for key, expected in tianyi_metadata(variant, hand).items():
                if self.metadata.get(key) != expected:
                    raise ValueError(f'Incompatible OpenPI server {key}: expected {expected!r}, got {self.metadata.get(key)!r}')
        except Exception:
            self.close()
            raise

    def infer(self, observation):
        if self._ws is None:
            raise RuntimeError('OpenPI connection is closed')
        connection = self._ws
        results = queue.Queue(maxsize=1)
        def exchange(payload):
            try:
                connection.send(payload)
                results.put((True, connection.recv(timeout=self._inference_timeout)))
            except Exception as exc:
                results.put((False, exc))
        try:
            worker = threading.Thread(target=exchange, args=(msgpack_numpy.packb(observation),), daemon=True)
            worker.start()
            try:
                ok, payload = results.get(timeout=self._inference_timeout)
            except queue.Empty:
                raise TimeoutError('OpenPI request exceeded the inference deadline') from None
            if not ok:
                raise payload
            if isinstance(payload, str):
                raise RuntimeError(f'OpenPI server error: {payload}')
            response = msgpack_numpy.unpackb(payload)
            if not isinstance(response, dict):
                raise ValueError('Expected an OpenPI response dictionary')
            return response
        except Exception:
            # A timed-out response must never be consumed as the next request's reply.
            self.close(abort=True)
            raise

    def close(self, *, abort=False):
        connection, self._ws = self._ws, None
        if connection is not None:
            if abort:
                try:
                    connection.socket.shutdown(socket.SHUT_RDWR)
                except OSError:
                    pass
            connection.close()
