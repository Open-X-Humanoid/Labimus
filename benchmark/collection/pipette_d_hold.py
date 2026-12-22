"""Single-env equivalent of StepTracker continuous placement window."""
class PlacementHold:
    def __init__(self, seconds=.5):
        self.seconds=float(seconds)
        self.reset()
    def reset(self):
        self.start=None
        self.last_step=None
        self.elapsed=0.
    def update(self, passing, step, dt):
        if dt<=0: raise ValueError("dt must be positive")
        continuous=self.last_step is not None and 0<=step-self.last_step<=1
        if not passing:
            self.start=None
        elif self.start is None or not continuous:
            self.start=step
        self.last_step=step
        self.elapsed=(step-self.start)*dt if self.start is not None else 0.
        return bool(passing and self.elapsed+1e-9>=self.seconds)
