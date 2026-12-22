"""Identity-pinned H2/H3 LingBot service with explicit per-episode RNG handshake.

This is the internal compatible service entrypoint. The exact deployed legacy
entrypoint remains preserved as ``serve_lingbot_verified.py`` for provenance.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path


from labimus.policies.episode_rng import EpisodeRngGate, PROTOCOL
from labimus.training.checkpoint_acceptance import canonical_joints, digest

SOURCE_REVISION = "be969b8fd117fb70550c5d4bf4bc328211b5b1b6"


def sha(path: str | Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def freeze(checkpoint, source, robot, norm, hand="h2", task="101"):
    if hand not in ("h2", "h3"):
        raise ValueError("hand must be h2 or h3")
    checkpoint, source = Path(checkpoint).resolve(), Path(source).resolve()
    if checkpoint.parent.name != "global_step_10000":
        raise ValueError("Expected final 10000 checkpoint")
    cli = checkpoint.parents[2] / "lingbotvla_cli.yaml"
    index = json.loads((checkpoint / "model.safetensors.index.json").read_text())
    shards = set(index["weight_map"].values())
    if shards != {p.name for p in checkpoint.glob("*.safetensors")}:
        raise ValueError("Shard file set mismatch")
    import yaml
    train_cfg = yaml.safe_load(cli.read_text())
    processor = Path(train_cfg["model"]["tokenizer_path"])
    files = [p for p in checkpoint.iterdir() if p.is_file()] + [cli, Path(robot).resolve(), Path(norm).resolve()]
    files += [p.resolve() for p in processor.iterdir() if p.is_file() and not p.name.endswith(".safetensors")]
    files += [Path(__file__).resolve()]
    files += list((source / "deploy").glob("*.py")) + list((source / "lingbotvla").rglob("*.py"))
    hashes = {str(p): sha(p) for p in sorted(set(files))}
    joints = canonical_joints(26 if hand == "h2" else 56)
    from labimus.evaluation.policy_image_color import policy_image_color
    options = {"hand": hand, "image_color": policy_image_color(task),
               "prediction_horizon": 50, "execution_horizon": 8, "precision": "fp32",
               "compile": False, "denoising_steps": 10}
    body = {"schema_version": 1 if hand == "h2" else 2, "model_family": "lingbot",
            "source_revision": SOURCE_REVISION, "training_steps": 10000, "tuning_mode": "full",
            "joint_names": joints, "action_semantics": "absolute_joint_position", "joint_unit": "rad",
            "camera_names": ["head"], "control_frequency_hz": 30,
            "prediction_horizon": 50, "parameter_precision": "fp32", "compute_precision": "fp32",
            "artifacts_sha256": digest(hashes), "normalization_sha256": sha(norm), "plan_sha256": sha(cli)}
    if hand == "h3":
        body["robot_control_contract"] = {"schema_id": "tianyi2_h3_absolute_joint_positions_v1",
                                           "action_dim": 56, "canonical_joint_names": joints}
    identity = {**body, "checkpoint_id": digest(body)}
    return {"checkpoint": str(checkpoint), "source": str(source), "robot": str(Path(robot).resolve()),
            "norm": str(Path(norm).resolve()), "files": hashes, "labimus_checkpoint": identity,
            "inference_options": options, "episode_rng_protocol": PROTOCOL}


class CheckedPolicy:
    def __init__(self, model, reset_fn, *, checkpoint_id, hand):
        if hand not in ("h2", "h3"):
            raise ValueError("hand must be h2 or h3")
        self.model, self.reset_fn, self.checkpoint_id, self.hand = model, reset_fn, checkpoint_id, hand
        self.dimension = 26 if hand == "h2" else 56
        self.ready = False
        self.gate = EpisodeRngGate(checkpoint_id, reset_fn)

    def invalidate(self):
        self.ready = False
        self.gate.token = None
        self.gate.seeded_mode = True

    def infer(self, request):
        import numpy as np
        if not isinstance(request, dict):
            raise ValueError("Expected dictionary request")
        reset = request.get("_labimus_reset")
        if reset is not None:
            if set(request) != {"_labimus_reset"} or not isinstance(reset, dict) or set(reset) != {"checkpoint_id", "seed"}:
                raise ValueError("Invalid episode reset request")
            ack = self.gate.reset(reset["checkpoint_id"], reset["seed"])
            self.ready = True
            return ack
        if not self.ready:
            raise ValueError("Episode RNG reset required")
        message = dict(request)
        episode = message.pop("_labimus_episode", {})
        if set(message) != {"observation.state", "observation.images.head", "task"}:
            raise ValueError("Unexpected observation request keys")
        state = np.asarray(message["observation.state"])
        image = np.asarray(message["observation.images.head"])
        if state.shape != (self.dimension,) or state.dtype.kind not in "fi" or not np.isfinite(state).all():
            raise ValueError("Invalid state dimension or values")
        if image.dtype != np.uint8 or image.ndim != 3 or image.shape[-1] != 3 or min(image.shape) < 1:
            raise ValueError("Expected HWC uint8 image")
        if not isinstance(message["task"], str) or not message["task"].strip():
            raise ValueError("Missing instruction")

        def run():
            result = self.model.infer(message)
            action = np.asarray(result.get("action"), dtype=np.float32)
            if action.shape != (50, self.dimension) or not np.isfinite(action).all():
                raise ValueError("Invalid model action chunk")
            return {"action": action}
        return self.gate.call(episode.get("token"), episode.get("sequence"), run)


def pin_processor_path(cli):
    import yaml
    expected = Path(yaml.safe_load(Path(cli).read_text())["model"]["tokenizer_path"]).resolve()
    override = os.environ.get("QWEN3VL_PATH")
    if override is not None and Path(override).resolve() != expected:
        raise ValueError("QWEN3VL_PATH differs from frozen training processor")
    os.environ["QWEN3VL_PATH"] = str(expected)
    return str(expected)


def reset_native_episode(model, seed, set_seed):
    set_seed(seed)
    model.global_step = 0
    model.last_action_chunk = None
    model.last_normalized_action_chunk = None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--receipt", required=True)
    parser.add_argument("--freeze", action="store_true")
    parser.add_argument("--hand", choices=("h2", "h3"), default="h2")
    parser.add_argument("--task", default="101", help="Task ID used to select the frozen camera channel contract")
    for name in ("checkpoint", "source", "robot", "norm"):
        parser.add_argument("--" + name)
    parser.add_argument("--port", type=int, default=18200)
    args = parser.parse_args()
    if args.freeze:
        record = freeze(args.checkpoint, args.source, args.robot, args.norm, args.hand, args.task)
        Path(args.receipt).write_text(json.dumps(record, indent=2))
        print(record["labimus_checkpoint"]["checkpoint_id"])
        return
    record = json.loads(Path(args.receipt).read_text())
    current = freeze(record["checkpoint"], record["source"], record["robot"], record["norm"], args.hand, args.task)
    if current != record:
        raise ValueError("Artifact identity or file set changed")
    pin_processor_path(Path(record["checkpoint"]).parents[2] / "lingbotvla_cli.yaml")
    sys.path.insert(0, record["source"])
    from deploy.lingbot_vla_v2_policy import LingbotVLAv2Server, set_seed_everywhere
    from deploy.websocket_policy_server import WebsocketPolicyServer
    from lingbotvla.data.vla_data.utils import FeatureTransform
    model = LingbotVLAv2Server(record["checkpoint"], robot_norm_path=record["norm"], use_length=50,
        chunk_ret=True, use_bf16=False, use_fp32=True, use_compile=False)
    if model.config.chunk_size != 50 or model.config.num_steps != 10:
        raise ValueError("Native inference configuration mismatch")
    transform = FeatureTransform(record["robot"], model.data_config, model.config, model.processor,
                                 chunk_size=model.config.chunk_size, norm_stats_path=record["norm"])
    model.vla.feature_transform = transform
    model.action_key = transform.org_features["actions"]
    def reset(seed): reset_native_episode(model, seed, set_seed_everywhere)
    checked = CheckedPolicy(model, reset, checkpoint_id=record["labimus_checkpoint"]["checkpoint_id"], hand=args.hand)
    metadata = {key: record[key] for key in ("labimus_checkpoint", "inference_options", "episode_rng_protocol")}
    class ExclusiveServer(WebsocketPolicyServer):
        busy = False
        async def _handler(self, websocket):
            if self.busy:
                await websocket.close(code=1013, reason="One simulation consumer only")
                return
            self.busy = True
            checked.invalidate()
            try:
                await super()._handler(websocket)
            finally:
                checked.invalidate()
                self.busy = False
    print(json.dumps({"ready": True, "port": args.port, **metadata}), flush=True)
    ExclusiveServer(checked, host="127.0.0.1", port=args.port, metadata=metadata).serve_forever()


if __name__ == "__main__":
    main()
