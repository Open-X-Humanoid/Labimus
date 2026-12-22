import unittest
from benchmark.evaluation.continuous_108 import ABCTracker, Observation, Thresholds


def sample(t, **kw):
    d=dict(t=t, position=(0,0,1), quaternion=(0,0,0,1), lift=.04,
           left_grip=True,right_grip=False,left_clearance=0,right_clearance=.1,
           left_relative=(0,0,0),right_relative=(0,0,0),
           left_relative_quat=(0,0,0,1),right_relative_quat=(0,0,0,1),
           in_target=False, airborne=True)
    d.update(kw)
    return Observation(**d)


class TestABC(unittest.TestCase):
    def feed(self,tr,start,end,**kw):
        for i in range(start,end+1): tr.update(sample(i/30,**kw))

    def test_default_a_half_second(self):
        tr=ABCTracker();self.feed(tr,0,14)
        self.assertFalse(tr.report()['completed'][0])
        tr.update(sample(.5))
        self.assertTrue(tr.report()['completed'][0])

    def test_c_new_half_second_boundary(self):
        tr=ABCTracker(Thresholds(grip_seconds=1.));self.feed(tr,0,30)
        self.feed(tr,31,61,left_grip=False,right_grip=True,left_clearance=.03)
        self.feed(tr,62,76,left_grip=False,left_clearance=.03,right_clearance=.03,in_target=True)
        self.assertFalse(tr.report()['success'])
        tr.update(sample(77/30,left_grip=False,left_clearance=.03,right_clearance=.03,in_target=True))
        self.assertTrue(tr.report()['success'])

    def test_ordered_success(self):
        tr=ABCTracker(Thresholds(grip_seconds=1.));self.feed(tr,0,30)
        self.assertEqual(tr.report()['completed'],[True,False,False])
        self.feed(tr,31,61,left_grip=False,right_grip=True,left_clearance=.03,right_clearance=0)
        self.assertEqual(tr.report()['completed'],[True,True,False])
        self.feed(tr,62,77,left_grip=False,left_clearance=.03,right_clearance=.03,in_target=True,airborne=False)
        self.assertTrue(tr.report()['success'])

    def test_cannot_skip(self):
        tr=ABCTracker(Thresholds(grip_seconds=1.));self.feed(tr,0,90,left_grip=False,in_target=True,left_clearance=.04)
        self.assertEqual(tr.finish()['first_failed_stage'],'A')

    def test_release_boundary_and_hold(self):
        tr=ABCTracker(Thresholds(grip_seconds=1.));self.feed(tr,0,30)
        self.feed(tr,31,100,left_grip=False,right_grip=True,left_clearance=.02)
        self.assertFalse(tr.report()['completed'][1])
        self.feed(tr,101,131,left_grip=False,right_grip=True,left_clearance=.021)
        self.assertTrue(tr.report()['completed'][1])

    def test_table_supported_handoff_rejected(self):
        tr=ABCTracker(Thresholds(grip_seconds=1.));self.feed(tr,0,30)
        self.feed(tr,31,90,left_grip=False,right_grip=True,left_clearance=.04,airborne=False)
        self.assertEqual(tr.finish()['first_failed_stage'],'B')

    def test_gap_breaks_dwell(self):
        tr=ABCTracker(Thresholds(grip_seconds=1.));tr.update(sample(0));tr.update(sample(2))
        self.assertFalse(tr.report()['completed'][0])

    def test_invalid_not_model_failure(self):
        tr=ABCTracker(Thresholds(grip_seconds=1.));tr.update(sample(0));tr.update(sample(.03,position=(float('nan'),0,1)))
        self.assertEqual(tr.finish()['status'],'invalid')
        self.assertIsNone(tr.report()['first_failed_stage'])

    def test_monotonic_time(self):
        tr=ABCTracker(Thresholds(grip_seconds=1.));tr.update(sample(1));tr.update(sample(.5))
        self.assertEqual(tr.finish()['status'],'invalid')

    def test_stability_and_left_clearance(self):
        tr=ABCTracker(Thresholds(grip_seconds=1.));self.feed(tr,0,30)
        self.feed(tr,31,61,left_grip=False,right_grip=True,left_clearance=.03)
        self.feed(tr,62,130,left_grip=False,left_clearance=0,right_clearance=.03,in_target=True)
        self.assertFalse(tr.report()['success'])
        for i in range(131,220):
            tr.update(sample(i/30,left_grip=False,left_clearance=.03,right_clearance=.03,
                             in_target=True,position=(.003*(i%2),0,1)))
        self.assertFalse(tr.report()['success'])

    def test_c_ignores_right_hand_distance(self):
        tr=ABCTracker(Thresholds(grip_seconds=1.));self.feed(tr,0,30)
        self.feed(tr,31,61,left_grip=False,right_grip=True,left_clearance=.03)
        self.feed(tr,62,77,left_grip=False,left_clearance=.03,right_clearance=0,in_target=True)
        self.assertTrue(tr.report()['success'])

    def test_relative_motion_rejects_slipping(self):
        tr=ABCTracker(Thresholds(grip_seconds=1.))
        for i in range(90):
            tr.update(sample(i/30,left_relative=(.03*(i%2),0,0)))
        self.assertFalse(tr.report()['completed'][0])

    def test_quaternion_sign_does_not_change_orientation(self):
        tr=ABCTracker(Thresholds(grip_seconds=1.))
        for i in range(31):
            tr.update(sample(i/30,left_relative_quat=(0,0,0,(-1)**i)))
        self.assertTrue(tr.report()['completed'][0])

    def test_new_episode_has_no_previous_completion(self):
        tr=ABCTracker(Thresholds(grip_seconds=1.));self.feed(tr,0,30)
        self.assertEqual(ABCTracker(Thresholds(grip_seconds=1.)).report()['completed'],[False]*3)

    def test_completed_a_retained_on_failure(self):
        tr=ABCTracker(Thresholds(grip_seconds=1.));self.feed(tr,0,30)
        r=tr.finish('drop');self.assertEqual(r['completed'],[True,False,False]);self.assertEqual(r['first_failed_stage'],'B')
        with self.assertRaises(RuntimeError):tr.update(sample(2))


class TestSummary(unittest.TestCase):
    def test_seed_rates_and_duplicates(self):
        from benchmark.evaluation.continuous_108 import summarize
        rows=[]
        for seed in (42,43,44):
            tr=ABCTracker(Thresholds(grip_seconds=1.));r=tr.finish()
            rows.append(dict(seed=seed,scene='a',result=r))
        s=summarize(rows,expected_per_seed=1)
        self.assertEqual(s['ABC_mean_percent'],0)
        self.assertEqual(s['ABC_sample_std_pp'],0)
        with self.assertRaises(ValueError):summarize(rows+rows[:1],expected_per_seed=1)

if __name__=='__main__':unittest.main()
