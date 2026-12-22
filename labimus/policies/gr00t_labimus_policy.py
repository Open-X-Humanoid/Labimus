"""GR00T N1.7 remote adapter with a strict Labimus boundary."""
from __future__ import annotations
import time
import numpy as np
import torch
from labimus.interfaces.policy_base import LabimusPolicy
from labimus.interfaces.observation import LabimusObservation, TaskContext
from labimus.interfaces.policy_output import PolicyOutput

class Gr00tLabimusPolicy(LabimusPolicy):
    name = "gr00t"
    def __init__(self, remote_host="127.0.0.1", remote_port=5555, timeout_ms=15000, client=None, action_horizon=16, hand="h2"):
        if not isinstance(action_horizon, int) or action_horizon < 1:
            raise ValueError("action_horizon must be a positive integer")
        from benchmark.configs.tianyi2_hands import hand_spec
        spec = hand_spec(hand)
        self.hand = hand
        self.action_dim = spec["action_dim"]
        self.group_sizes = dict(spec["group_sizes"])
        self.action_horizon = action_horizon
        self._chunk = None
        self._index = 0
        if client is None:
            from gr00t.policy.server_client import PolicyClient
            client = PolicyClient(remote_host, remote_port, timeout_ms=timeout_ms, strict=False)
        self.client = client
        socket = getattr(client, "socket", None)
        if socket is not None and hasattr(socket, "setsockopt"):
            # GR00T's client stores timeout_ms but does not apply it to ZeroMQ.
            socket.setsockopt(27, int(timeout_ms))  # zmq.RCVTIMEO
            socket.setsockopt(28, int(timeout_ms))  # zmq.SNDTIMEO
            socket.setsockopt(17, 0)  # zmq.LINGER
        self.context = None
        self._verified_checkpoint_id = None
    def reset(self, task_context: TaskContext) -> None:
        self._chunk = None
        self._index = 0
        self.context = task_context
        if self._verified_checkpoint_id is not None:
            self.client.call_endpoint('labimus_reset', {'expected_checkpoint_id': self._verified_checkpoint_id})
        else:
            reset = getattr(self.client, "reset", None)
            if callable(reset): reset()
    def get_action(self, observation: LabimusObservation) -> PolicyOutput:
        if self.context is None: raise RuntimeError("call reset(task_context) before get_action()")
        if not isinstance(self.context.instruction, str) or not self.context.instruction.strip():
            raise ValueError("GR00T requires a nonempty instruction")
        if self._chunk is not None and self._index < self.action_horizon:
            return self._take_action(0.0, False)
        if observation.state.shape != (self.action_dim,):
            raise ValueError(f"GR00T expected state ({self.action_dim},), got {tuple(observation.state.shape)}")
        groups = {}
        cursor = 0
        for key in ("left_arm", "left_hand", "right_arm", "right_hand"):
            width = self.group_sizes[key]
            groups[key] = observation.state[cursor:cursor + width].cpu().numpy()[None, None]
            cursor += width
        request = {"video": {"head": observation.images["head"].detach().cpu().numpy()[None, None].transpose(0,1,3,4,2)},
                   "state": groups,
                   "language": {"annotation.human.action.task_description": [[self.context.instruction]]}}
        t=time.monotonic()
        if self._verified_checkpoint_id is not None:
            payload = {'expected_checkpoint_id': self._verified_checkpoint_id, 'observation': request}
            if self.hand == 'h3':
                payload['control_schema_id'] = 'tianyi2_h3_absolute_joint_positions_v1'
            result = self.client.call_endpoint('labimus_get_action', payload)
        else:
            result = self.client.get_action(request)
        latency=(time.monotonic()-t)*1000
        action, info = result
        parts=[]
        dims=self.group_sizes
        for key in ("left_arm","left_hand","right_arm","right_hand"):
            if key not in action: raise ValueError(f"GR00T action missing joint group {key}")
            value=np.asarray(action[key],dtype=np.float32)
            if value.ndim != 3 or value.shape[0] != 1:
                raise ValueError(f"GR00T group {key} must have shape (1,H,D)")
            value=value[0]
            if value.ndim != 2 or value.shape[1] != dims[key]: raise ValueError(f"GR00T group {key} has invalid shape {value.shape}")
            parts.append(value)
        chunk=np.concatenate(parts,axis=1)
        if chunk.ndim!=2 or chunk.shape[1]!=self.action_dim or not np.isfinite(chunk).all():
            raise ValueError(f"GR00T action must be finite (H,{self.action_dim})")
        if len(chunk) < self.action_horizon:
            raise ValueError("GR00T chunk is shorter than action_horizon")
        self._chunk = chunk.copy()
        self._index = 0
        return self._take_action(latency, True)

    def _take_action(self, latency, did_fetch):
        action = torch.from_numpy(self._chunk[self._index].copy())
        self._index += 1
        return PolicyOutput(action, aux={"latency_ms":latency,"chunk_shape":tuple(self._chunk.shape),"execution_horizon":self.action_horizon,"did_fetch":did_fetch}).validate(dimension=self.action_dim)
    def get_server_metadata(self):
        return self.client.call_endpoint('labimus_metadata', requires_input=False)

    def bind_server_identity(self, checkpoint_id):
        self._verified_checkpoint_id = checkpoint_id

    def close(self):
        close = getattr(self.client, 'close', None)
        if callable(close):
            close()
            return
        socket=getattr(self.client,"socket",None)
        if socket is not None: socket.close(0)
