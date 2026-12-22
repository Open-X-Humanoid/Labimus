"""Apply the same lower-body/head posture targets as Tianyi2 collection."""
import gymnasium as gym


class Tianyi2PostureWrapper(gym.Wrapper):
    def __init__(self, env):
        super().__init__(env)
        from benchmark.adapters.tianyi2 import Tianyi2EnvAdapter

        self.adapter = Tianyi2EnvAdapter(env.unwrapped)

    def step(self, action):
        self.adapter.apply_static_posture_targets()
        return self.env.step(action)
