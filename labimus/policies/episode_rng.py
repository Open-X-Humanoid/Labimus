"""Explicit episode RNG handshake for serial evaluation model services.

Tokens prevent another reset/reconnect from silently replacing an active stream.
One gate is shared by a model service; concurrent episodes are deliberately rejected.
"""
import threading
import uuid

PROTOCOL = 'labimus_episode_rng_v1'


def validate_seed(seed):
    if type(seed) is not int or not 0 <= seed < 2**32:
        raise ValueError('episode seed must be a uint32 integer')


class EpisodeRngGate:
    def __init__(self, checkpoint_id, reseed):
        self.checkpoint_id = checkpoint_id
        self.reseed = reseed
        self.token = None
        self.sequence = 0
        self.seeded_mode = False
        self.lock = threading.RLock()

    def reset(self, expected_checkpoint_id, seed):
        if expected_checkpoint_id != self.checkpoint_id:
            raise ValueError('episode checkpoint identity differs')
        validate_seed(seed)
        with self.lock:
            # Invalidate the previous stream even if reset fails halfway through.
            self.token = None
            self.seeded_mode = True
            self.reseed(seed)
            self.token = uuid.uuid4().hex
            self.sequence = 0
            return dict(protocol=PROTOCOL, checkpoint_id=self.checkpoint_id,
                        seed=seed, token=self.token)

    def call(self, token, sequence, function):
        with self.lock:
            if not self.seeded_mode and token is None and sequence is None:
                return function()  # Historical, explicitly unseeded mode.
            if self.token is None or token != self.token:
                raise ValueError('episode token is missing or stale; reset required')
            if type(sequence) is not int or sequence != self.sequence:
                raise ValueError('episode chunk sequence differs')
            try:
                result = function()
            except BaseException:
                self.token = None
                raise
            self.sequence += 1
            return result


def reseed_native(policy, family, seed):
    """Reset the pinned backend's native RNG, not the sampling algorithm."""
    validate_seed(seed)
    if family == 'pi05':
        import jax
        if not hasattr(policy, '_rng') or getattr(policy, '_is_pytorch_model', False):
            raise ValueError('Expected pinned native JAX OpenPI policy RNG')
        policy._rng = jax.random.key(seed)
    else:
        import random
        import numpy as np
        import torch
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)


class SeededInference:
    """OpenPI control messages share their existing websocket transport."""
    def __init__(self, policy, checkpoint_id, family):
        self.policy = policy
        self.gate = EpisodeRngGate(checkpoint_id, lambda seed: reseed_native(policy, family, seed))

    def infer(self, request):
        request = dict(request)
        reset = request.pop('_labimus_reset', None)
        if reset is not None:
            if request:
                raise ValueError('episode reset cannot contain an observation')
            return self.gate.reset(reset['checkpoint_id'], reset['seed'])
        episode = request.pop('_labimus_episode', {})
        if self.gate.seeded_mode and 'request_seed' in request:
            raise ValueError('per-request seed cannot override episode RNG')
        return self.gate.call(episode.get('token'), episode.get('sequence'),
                              lambda: self.policy.infer(request))


class EpisodeSeedClient:
    def __init__(self, seed, checkpoint_id, metadata):
        validate_seed(seed)
        if metadata.get('episode_rng_protocol') != PROTOCOL:
            raise ValueError('Server does not support verified episode RNG reset')
        self.seed, self.checkpoint_id = seed, checkpoint_id
        self.token = None
        self.sequence = 0

    def accept_reset(self, ack):
        self.token = None
        if (not isinstance(ack, dict) or ack.get('protocol') != PROTOCOL
                or ack.get('checkpoint_id') != self.checkpoint_id or ack.get('seed') != self.seed
                or not isinstance(ack.get('token'), str) or not ack['token']):
            raise ValueError('Server did not acknowledge requested episode RNG seed')
        self.token, self.sequence = ack['token'], 0

    def request(self):
        if self.token is None:
            raise ValueError('Episode RNG reset has not been acknowledged')
        return dict(token=self.token, sequence=self.sequence)

    def advance(self):
        self.sequence += 1

    def reset_payload(self):
        self.token = None
        return {'_labimus_reset': {'checkpoint_id': self.checkpoint_id, 'seed': self.seed}}

    def evidence(self):
        return dict(policy_rng_seed=self.seed, policy_rng_protocol=PROTOCOL,
                    policy_rng_seed_verified=self.token is not None)
