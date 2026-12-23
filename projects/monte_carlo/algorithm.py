"""기본 Q 표를 유지하고 에피소드가 끝난 뒤 매 방문의 할인 수익으로 학습한다."""
import random

from argos_research_lab.learning import (
    DecisionRunner, RLAlgorithmBase, SyntheticMarket, TrainerBase, state_offset,
)


class Algorithm(RLAlgorithmBase):
    def CreateTrainer(self):
        return ReturnTrainer(self)


class ReturnTrainer(TrainerBase):
    def Train(self, ctx):
        initial = self.q.copy()
        if ctx.resume is not None:
            self.RestoreState(ctx)
        runner = DecisionRunner(self.algorithm.Execute)
        for epoch in range(self.done, ctx.epochs):
            market, memory = SyntheticMarket(ctx.bars, ctx.cost_bps), None
            rng = random.Random((epoch << 31) | ctx.seed)
            trajectory = []
            for _ in range(len(ctx.bars) - 1):
                decision = runner.decide(market.obs, memory, rng)
                action = decision["target"]
                index = state_offset(market.obs, memory) + action
                memory = decision["memory_after"]
                reward = self.algorithm.Reward(market.Step((action,)))
                self.total_reward += reward
                trajectory.append((index, reward))

            # 역순은 관측이 끝난 훈련 궤적의 수익 계산에만 사용한다.
            discounted = 0.0
            for index, reward in reversed(trajectory):
                discounted = reward + 0.9 * discounted
                error = discounted - self.q[index]
                self.q[index] += 0.15 * error
                self.squared_error += error ** 2
            self.algorithm.weights = tuple(self.q)
            self.done = epoch + 1
            if ctx.checkpoint_callback is not None:
                ctx.checkpoint_callback(self.SaveState(ctx))
            ctx.progress(self.done, ctx.epochs)
        steps = ctx.epochs * (len(ctx.bars) - 1)
        return dict(initial_weights=initial, weights=self.q, metrics=dict(
            epochs=ctx.epochs, steps=steps, mean_episode_reward=self.total_reward / ctx.epochs,
            mean_squared_return_error=self.squared_error / steps,
            changed_weights=sum(a != b for a, b in zip(initial, self.q))))
