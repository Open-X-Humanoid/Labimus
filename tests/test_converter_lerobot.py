# Copyright (c) 2026, Benchmark authors.
# SPDX-License-Identifier: Apache-2.0
"""HDF5 -> LeRobot converter. extract_episode_frames is pure
Python (h5py/numpy/cv2 only) and hermetic: every test builds its own tiny
synthetic demo HDF5 in tmp_path (real JPEG-encoded frames via cv2.imencode,
same vlen-uint8 layout as collected episodes).

action[t] = state[t+1] is a NEXT-STATE PROXY (one frame ahead), not a
ground-truth command -- puppet_align itself is post-step measured feedback,
not an independently recorded controller target. Every test here treats that
shift as the thing under test, not an assumption to route around.
"""
from __future__ import annotations

import os
import json

import h5py
import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")

from labimus.dataset.converter_lerobot import extract_episode_frames

T = 5  # raw puppet_align frame count


@pytest.fixture(autouse=True)
def isolated_dataset_cache(tmp_path, monkeypatch):
    datasets = pytest.importorskip("datasets")
    import datasets.config
    cache = tmp_path / "hf_datasets_cache"
    cache.mkdir()
    monkeypatch.setenv("HF_DATASETS_CACHE", str(cache))
    monkeypatch.setattr(datasets.config, "HF_DATASETS_CACHE", cache)


def _write_demo(path, l_arm, l_hand, r_arm, r_hand, images, instruction="do the thing"):
    """images: list of (H, W, 3) uint8 BGR arrays, len == T, matching camera_head's
    real channel order (camera_color_channel/camera_head == b"bgr", confirmed on
    real data)."""
    with h5py.File(path, "w") as f:
        puppet = f.create_group("puppet")
        puppet.create_group("arm_left_position_align").create_dataset("data", data=l_arm.astype(np.float32))
        puppet.create_group("end_effector_left_position_align").create_dataset("data", data=l_hand.astype(np.float32))
        puppet.create_group("arm_right_position_align").create_dataset("data", data=r_arm.astype(np.float32))
        puppet.create_group("end_effector_right_position_align").create_dataset("data", data=r_hand.astype(np.float32))

        cam_group = f.create_group("camera_observations").create_group("color_images")
        dt = h5py.special_dtype(vlen=np.dtype("uint8"))
        ds = cam_group.create_dataset("camera_head", (len(images),), dtype=dt)
        for i, img_bgr in enumerate(images):
            ok, buf = cv2.imencode(".jpg", img_bgr)
            assert ok
            ds[i] = np.frombuffer(buf.tobytes(), dtype=np.uint8)

        meta = f.create_group("metadata")
        meta.create_dataset("language_instruction", data=instruction.encode("utf-8"))


def _solid_bgr_frames(count, size=4):
    """Frame t is a solid color (t*10, t*10, t*10) BGR -- lets tests identify
    which raw frame index survived into which output record."""
    return [np.full((size, size, 3), t * 10, dtype=np.uint8) for t in range(count)]


@pytest.fixture
def demo_path(tmp_path):
    rng = np.random.default_rng(0)
    l_arm = rng.uniform(-0.5, 0.5, size=(T, 7)).astype(np.float32)
    l_hand = rng.uniform(-0.5, 0.5, size=(T, 6)).astype(np.float32)
    r_arm = rng.uniform(-0.5, 0.5, size=(T, 7)).astype(np.float32)
    r_hand = rng.uniform(-0.5, 0.5, size=(T, 6)).astype(np.float32)
    path = tmp_path / "demo.hdf5"
    _write_demo(path, l_arm, l_hand, r_arm, r_hand, _solid_bgr_frames(T))
    return path, (l_arm, l_hand, r_arm, r_hand)


def test_extract_episode_frames_returns_t_minus_1_frames(demo_path):
    path, _ = demo_path
    frames = extract_episode_frames(str(path))
    assert len(frames) == T - 1  # last raw frame has no successor to serve as its action


def test_action_is_next_state_proxy_state_shifted_by_one_frame(demo_path):
    path, (l_arm, l_hand, r_arm, r_hand) = demo_path
    order1 = np.concatenate([l_arm, l_hand, r_arm, r_hand], axis=1)
    frames = extract_episode_frames(str(path))

    for t, frame in enumerate(frames):
        assert np.array_equal(frame["state"], order1[t])
        assert np.array_equal(frame["action"], order1[t + 1])  # next-state proxy


def test_state_and_action_are_independent_arrays_not_shared_views(demo_path):
    path, _ = demo_path
    frames = extract_episode_frames(str(path))
    frame0 = frames[0]
    frame0["state"][0] = 999.0
    assert frame0["action"][0] != 999.0  # mutating state must not mutate action


def test_state_action_dtype_and_shape(demo_path):
    path, _ = demo_path
    frames = extract_episode_frames(str(path))
    for frame in frames:
        assert frame["state"].shape == (26,)
        assert frame["state"].dtype == np.float32
        assert frame["action"].shape == (26,)
        assert frame["action"].dtype == np.float32


def test_image_is_uint8_rgb_hwc_and_matches_source_frame_index(demo_path):
    path, _ = demo_path
    frames = extract_episode_frames(str(path))
    for t, frame in enumerate(frames):
        img = frame["image"]
        assert img.dtype == np.uint8
        assert img.shape == (4, 4, 3)  # HWC
        # source frame t was solid BGR (t*10, t*10, t*10); RGB conversion of an
        # equal-channel gray value is a no-op, so the value must survive exactly.
        assert np.array_equal(img[0, 0], [t * 10, t * 10, t * 10])


def test_language_instruction_is_the_same_string_on_every_frame(demo_path):
    path, _ = demo_path
    frames = extract_episode_frames(str(path))
    assert all(frame["task"] == "do the thing" for frame in frames)


def test_corrupt_jpeg_raises_runtime_error(tmp_path):
    rng = np.random.default_rng(1)
    l_arm = rng.uniform(-0.5, 0.5, size=(T, 7)).astype(np.float32)
    path = tmp_path / "demo_corrupt.hdf5"
    with h5py.File(path, "w") as f:
        puppet = f.create_group("puppet")
        puppet.create_group("arm_left_position_align").create_dataset("data", data=l_arm)
        puppet.create_group("end_effector_left_position_align").create_dataset("data", data=np.zeros((T, 6), dtype=np.float32))
        puppet.create_group("arm_right_position_align").create_dataset("data", data=np.zeros((T, 7), dtype=np.float32))
        puppet.create_group("end_effector_right_position_align").create_dataset("data", data=np.zeros((T, 6), dtype=np.float32))

        cam_group = f.create_group("camera_observations").create_group("color_images")
        dt = h5py.special_dtype(vlen=np.dtype("uint8"))
        ds = cam_group.create_dataset("camera_head", (T,), dtype=dt)
        for i in range(T):
            ds[i] = np.frombuffer(b"not a real jpeg", dtype=np.uint8)

        meta = f.create_group("metadata")
        meta.create_dataset("language_instruction", data=b"do the thing")

    with pytest.raises(RuntimeError, match="failed to decode"):
        extract_episode_frames(str(path))


def test_convert_directory_writes_a_loadable_lerobot_dataset(tmp_path):
    from labimus.dataset.converter_lerobot import convert_directory_to_lerobot_dataset

    rng = np.random.default_rng(2)
    source_dir = tmp_path / "source_demos"
    source_dir.mkdir()
    for i in range(2):
        l_arm = rng.uniform(-0.5, 0.5, size=(T, 7)).astype(np.float32)
        l_hand = rng.uniform(-0.5, 0.5, size=(T, 6)).astype(np.float32)
        r_arm = rng.uniform(-0.5, 0.5, size=(T, 7)).astype(np.float32)
        r_hand = rng.uniform(-0.5, 0.5, size=(T, 6)).astype(np.float32)
        _write_demo(source_dir / f"demo_{i}.hdf5", l_arm, l_hand, r_arm, r_hand, _solid_bgr_frames(T), instruction=f"task {i}")

    output_root = tmp_path / "lerobot_out"
    ds = convert_directory_to_lerobot_dataset(
        source_dir=str(source_dir), repo_id="tianyi2/unit_test", root=str(output_root), fps=30,
    )

    assert ds.meta.total_episodes == 2
    assert ds.meta.total_frames == 2 * (T - 1)
    assert ds.meta.fps == 30

    metadata = [json.loads(line) for line in
                (output_root / "canonical_metadata.jsonl").read_text().splitlines()]
    assert [row["episode_id"] for row in metadata] == [0, 1]
    assert all(row["task_id"] == "tianyi2/unit_test" for row in metadata)
    assert all(row["workflow_id"] is None for row in metadata)
    assert all(row["boundary_snapshot"] is None for row in metadata)
    assert all(row["step_start_frame"] == 0 and row["step_end_frame"] == T - 2 for row in metadata)
    assert [os.path.basename(row["source_file"]) for row in metadata] == ["demo_0.hdf5", "demo_1.hdf5"]

    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    reloaded = LeRobotDataset(repo_id="tianyi2/unit_test", root=str(output_root))
    assert len(reloaded) == 2 * (T - 1)
    item = reloaded[0]
    assert item["observation.state"].shape == (26,)
    assert item["action"].shape == (26,)
    assert item["observation.images.head"].shape == (3, 4, 4)
    assert item["task"] in ("task 0", "task 1")


def test_convert_directory_skips_episode_with_corrupt_jpeg_but_keeps_going(tmp_path):
    from labimus.dataset.converter_lerobot import convert_directory_to_lerobot_dataset

    rng = np.random.default_rng(3)
    source_dir = tmp_path / "source_demos"
    source_dir.mkdir()

    good_l_arm = rng.uniform(-0.5, 0.5, size=(T, 7)).astype(np.float32)
    _write_demo(
        source_dir / "demo_good.hdf5", good_l_arm, np.zeros((T, 6), dtype=np.float32),
        np.zeros((T, 7), dtype=np.float32), np.zeros((T, 6), dtype=np.float32), _solid_bgr_frames(T),
    )

    with h5py.File(source_dir / "demo_bad.hdf5", "w") as f:
        puppet = f.create_group("puppet")
        puppet.create_group("arm_left_position_align").create_dataset("data", data=np.zeros((T, 7), dtype=np.float32))
        puppet.create_group("end_effector_left_position_align").create_dataset("data", data=np.zeros((T, 6), dtype=np.float32))
        puppet.create_group("arm_right_position_align").create_dataset("data", data=np.zeros((T, 7), dtype=np.float32))
        puppet.create_group("end_effector_right_position_align").create_dataset("data", data=np.zeros((T, 6), dtype=np.float32))
        cam_group = f.create_group("camera_observations").create_group("color_images")
        dt = h5py.special_dtype(vlen=np.dtype("uint8"))
        ds = cam_group.create_dataset("camera_head", (T,), dtype=dt)
        for i in range(T):
            ds[i] = np.frombuffer(b"not a real jpeg", dtype=np.uint8)
        f.create_group("metadata").create_dataset("language_instruction", data=b"bad demo")

    output_root = tmp_path / "lerobot_out"
    result = convert_directory_to_lerobot_dataset(
        source_dir=str(source_dir), repo_id="tianyi2/unit_test_skip", root=str(output_root), fps=30,
    )

    assert result.meta.total_episodes == 1  # only demo_good converted; demo_bad skipped, not crashed


@pytest.mark.parametrize('field,width', [
    ('arm_left_position_align', 6), ('end_effector_left_position_align', 7),
])
def test_rejects_incorrect_joint_layout(demo_path, field, width):
    path, _ = demo_path
    with h5py.File(path, 'r+') as f:
        del f[f'puppet/{field}/data']
        f.create_dataset(f'puppet/{field}/data', data=np.zeros((T, width)))
    with pytest.raises(ValueError, match='shape'):
        extract_episode_frames(str(path))


def test_rejects_episode_without_successor(demo_path):
    path, _ = demo_path
    with h5py.File(path, 'r+') as f:
        for group in f['puppet'].values():
            data = group['data'][:1]
            del group['data']
            group.create_dataset('data', data=data)
    with pytest.raises(ValueError, match='at least two'):
        extract_episode_frames(str(path))


def test_converts_bgr_jpeg_to_rgb(demo_path):
    path, _ = demo_path
    with h5py.File(path, 'r+') as f:
        ok, jpeg = cv2.imencode('.jpg', np.full((4, 4, 3), [10, 40, 200], dtype=np.uint8))
        assert ok
        f['camera_observations/color_images/camera_head'][0] = jpeg.ravel()
    pixel = extract_episode_frames(str(path))[0]['image'][0, 0]
    np.testing.assert_allclose(pixel, [200, 40, 10], atol=2)


@pytest.mark.parametrize('kwargs', [{'fps': 0}, {'num_demos': 0}, {'num_demos': -1}])
def test_rejects_invalid_conversion_limits(tmp_path, kwargs):
    from labimus.dataset.converter_lerobot import convert_directory_to_lerobot_dataset
    with pytest.raises(ValueError):
        convert_directory_to_lerobot_dataset(str(tmp_path), 'test/limits', str(tmp_path/'out'), **kwargs)

def test_empty_jpeg_raises_runtime_error(demo_path):
    path, _ = demo_path
    with h5py.File(path, 'r+') as f:
        f['camera_observations/color_images/camera_head'][0] = np.array([], dtype=np.uint8)
    with pytest.raises(RuntimeError, match='failed to decode'):
        extract_episode_frames(str(path))


def test_rejects_camera_feedback_count_mismatch(demo_path):
    path, _ = demo_path
    with h5py.File(path, 'r+') as f:
        del f['camera_observations/color_images/camera_head']
        f.create_dataset('camera_observations/color_images/camera_head', data=np.zeros(T-1))
    with pytest.raises(ValueError, match='camera_head has'):
        extract_episode_frames(str(path))


def test_rejects_existing_output_without_modification(tmp_path):
    from labimus.dataset.converter_lerobot import convert_directory_to_lerobot_dataset
    output = tmp_path/'output'
    output.mkdir()
    sentinel = output/'keep.txt'
    sentinel.write_text('keep')
    with pytest.raises(FileExistsError):
        convert_directory_to_lerobot_dataset(str(tmp_path), 'test/existing', str(output))
    assert sentinel.read_text() == 'keep'
    assert list(output.iterdir()) == [sentinel]


def test_cli_converts_only_requested_episode(demo_path, tmp_path):
    import subprocess
    import sys
    path, _ = demo_path
    output = tmp_path/'cli-output'
    result = subprocess.run([
        sys.executable, '-m', 'labimus.dataset.converter_lerobot',
        '--source_demos_dir', str(path.parent), '--output_root', str(output),
        '--repo_id', 'test/cli', '--num_demos', '1', '--fps', '15',
    ], capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr
    info = json.loads((output/'meta/info.json').read_text())
    assert info['total_episodes'] == 1
    assert info['total_frames'] == T-1
    assert info['fps'] == 15



def test_h3_uses_all_four_groups_in_physical_order(tmp_path):
    widths = (7, 21, 7, 21)
    parts = [
        np.arange(T * width, dtype=np.float32).reshape(T, width) + group * 1000
        for group, width in enumerate(widths)
    ]
    path = tmp_path / "demo_h3.hdf5"
    _write_demo(path, *parts, _solid_bgr_frames(T))

    with pytest.raises(ValueError, match="expected shape"):
        extract_episode_frames(str(path), hand="h2")
    frames = extract_episode_frames(str(path), hand="h3")
    combined = np.concatenate(parts, axis=1)
    np.testing.assert_array_equal(np.stack([frame["state"] for frame in frames]), combined[:-1])
    np.testing.assert_array_equal(np.stack([frame["action"] for frame in frames]), combined[1:])
