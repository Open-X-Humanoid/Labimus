import unittest
from types import SimpleNamespace
from benchmark.evaluation.continuous_108_runner import run_episode
from benchmark.tests.test_108_continuous_abc import sample

class Env:
    def __init__(self):self.resets=0;self.steps=0
    def reset(self):self.resets+=1;return {},{}
    def step(self,action):self.steps+=1;return {},0,False,False,{}
class Policy:
    def reset(self):pass
    def get_action(self,env,obs):return 0
class RunnerTest(unittest.TestCase):
    def test_continuous_success(self):
        env=Env()
        def observe(t):
            if t<=.6:return sample(t)
            if t<=1.3:return sample(t,left_grip=False,right_grip=True,left_clearance=.03)
            return sample(t,left_grip=False,left_clearance=.03,in_target=True)
        r=run_episode(env,Policy(),observe,dt=1/30,duration=3,settle=0)
        self.assertTrue(r['success']);self.assertEqual(env.resets,1)
    def test_timeout_no_skip(self):
        e=Env();r=run_episode(e,Policy(),lambda t:sample(t,left_grip=False),dt=.05,duration=1,settle=0)
        self.assertEqual(r['first_failed_stage'],'A');self.assertEqual(e.steps,20)
    def test_unexpected_termination_invalid(self):
        e=Env();e.step=lambda a:({},0,True,False,{})
        r=run_episode(e,Policy(),lambda t:sample(t),dt=.05,duration=1,settle=0)
        self.assertEqual(r['status'],'invalid')
