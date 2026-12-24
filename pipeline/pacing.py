"""Decides how long to train, so GPU hours are not spent on epochs that no longer help.

Pace: warm up, hold the learning rate, and wind down as soon as a held-out score stops improving
or the time limit gets close. choose_epochs: the smallest epoch count that is as good as the best.
The held-out score must not come from the fold that is reported later.
"""


class Pace:
    def __init__(self, max_steps, min_gain=0.005, patience=2, warm=0.05, tail=0.15, max_hours=None):
        self.max_steps, self.min_gain, self.patience, self.tail_part, self.max_hours = max_steps, min_gain, patience, tail, max_hours
        self.warm, self.scores, self.end, self.why = max(1, int(warm * max_steps)), [], max_steps, "all planned steps"
        self.tail = max(self.warm, int(max_steps * (1 - tail)))  # step at which the learning rate starts to fall

    def _wind_down(self, step, why):
        if step < self.tail:
            self.tail, self.end, self.why = step, step + max(1, int(step * self.tail_part)), why

    def lr(self, step):
        """Multiplier for the learning rate."""
        if step < self.warm:
            return (step + 1) / self.warm
        return 1.0 if step < self.tail else max(0.0, (self.end - step) / max(1, self.end - self.tail))

    def probe(self, step, score):
        """Report a held-out score. Winds down when the last `patience` scores bring too little."""
        self.scores.append([step, float(score)])
        s = [x[1] for x in self.scores]
        if len(s) > self.patience and max(s[-self.patience:]) < max(s[:-self.patience]) + self.min_gain:
            self._wind_down(step, "held-out score stopped improving")

    def clock(self, step, hours_used, hours_per_step):
        """Report the time. Winds down early enough to finish inside the limit."""
        if self.max_hours and step >= self.warm and hours_used + hours_per_step * step * self.tail_part >= self.max_hours * 0.97:
            self._wind_down(step, "time limit")

    def done(self, step):
        return step >= self.end

    def state(self):
        return dict(self.__dict__)

    def load(self, state):
        self.__dict__.update(state)
        return self


def choose_epochs(scores, tolerance=0.005):
    """scores[i] is the held-out score after epoch i + 1."""
    return next(i + 1 for i, s in enumerate(scores) if s >= max(scores) - tolerance)
