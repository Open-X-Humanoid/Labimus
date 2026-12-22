import pytest

from labimus.evaluation.policy_image_color import policy_image_color


@pytest.mark.parametrize("task", ["109", "109-start_the_mixer"])
def test_only_stirrer_uses_legacy_bgr(task):
    assert policy_image_color(task) == "legacy_bgr"


@pytest.mark.parametrize(
    "task",
    ["106-A", "106-B", "106-D", "106-long", "101", "103", "108", "101-long", "108-long"],
)
def test_all_other_tasks_use_rgb(task):
    assert policy_image_color(task) == "rgb"


def test_policy_color_wrapper_swaps_only_for_legacy_bgr():
    import torch
    from benchmark.evaluation.policy_image_color import PolicyImageColor

    class Capture:
        def get_action(self, env, observation):
            return observation

    image = torch.tensor([[[[1, 2, 3]]]], dtype=torch.uint8)
    observation = {"camera_obs": {"head_rgb": image}}
    adapted = PolicyImageColor(Capture(), "legacy_bgr").get_action(None, observation)
    assert adapted["camera_obs"]["head_rgb"].tolist() == [[[[3, 2, 1]]]]
    assert observation["camera_obs"]["head_rgb"].tolist() == [[[[1, 2, 3]]]]
    unchanged = PolicyImageColor(Capture(), "rgb").get_action(None, observation)
    assert unchanged["camera_obs"]["head_rgb"] is image
