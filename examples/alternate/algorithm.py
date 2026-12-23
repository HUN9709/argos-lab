from argos_research_lab.learning import RLAlgorithmBase


class Algorithm(RLAlgorithmBase):
    """기본 학습기를 유지하고 손실에 두 배의 벌점을 부여한다."""

    def Reward(self, transition):
        net = super().Reward(transition)
        return 2 * net if net < 0 else net
