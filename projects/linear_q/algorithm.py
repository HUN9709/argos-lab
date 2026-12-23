"""두 행동에 여섯 계수씩 배정하는 선형 Q 함수와 대응 학습기."""
import random

from argos_research_lab.learning import (
    DecisionRunner, PolicyOutput, RLAlgorithmBase, SyntheticMarket, TrainerBase,
)


def features(obs, memory):
    previous = obs.close if memory is None else memory
    change = 100.0 * (obs.close / previous - 1.0)
    body = 100.0 * (obs.close / obs.open - 1.0)
    return (1.0, change, body, float(obs.held), change * obs.held, body * obs.held)


class Algorithm(RLAlgorithmBase):
    def Execute(self, observation, memory):
        x = features(observation, memory)
        scores = tuple(sum(self.weights[start + i] * value for i, value in enumerate(x))
                       for start in (0, 6))
        return PolicyOutput(scores, observation.close)

    def CreateTrainer(self):
        return LinearTrainer(self)


class LinearTrainer(TrainerBase):
    def Train(self, ctx):
        initial = self.q.copy()
        if ctx.resume is not None:
            self.RestoreState(ctx)
        model = self.algorithm
        runner = DecisionRunner(model.Execute)
        for epoch in range(self.done, ctx.epochs):
            rng = random.Random((epoch << 31) | ctx.seed)
            market, memory = SyntheticMarket(ctx.bars, ctx.cost_bps), None
            for t in range(len(ctx.bars) - 1):
                x = features(market.obs, memory)
                decision = runner.decide(market.obs, memory, rng)
                action, memory = decision["target"], decision["memory_after"]
                transition = market.Step((action,))
                reward = model.Reward(transition)
                future = 0.0
                if t + 2 < len(ctx.bars):
                    future = max(model.Execute(transition.after, memory).scores)
                error = reward + 0.9 * future - decision["scores"][action]
                rate = 0.1 / (1.0 + sum(value ** 2 for value in x))
                for i, value in enumerate(x):
                    self.q[6 * action + i] += rate * error * value
                model.weights = tuple(self.q)
                self.total_reward += reward
                self.squared_error += error ** 2
            self.done = epoch + 1
            if ctx.checkpoint_callback is not None:
                ctx.checkpoint_callback(self.SaveState(ctx))
            ctx.progress(self.done, ctx.epochs)
        steps = ctx.epochs * (len(ctx.bars) - 1)
        return dict(initial_weights=initial, weights=self.q, metrics=dict(
            epochs=ctx.epochs, steps=steps, mean_episode_reward=self.total_reward / ctx.epochs,
            mean_squared_td_error=self.squared_error / steps,
            changed_weights=sum(a != b for a, b in zip(initial, self.q))))
