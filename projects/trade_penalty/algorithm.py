from argos_research_lab.learning import RLAlgorithmBase


class Algorithm(RLAlgorithmBase):
    """실제 체결에만 4bp의 학습 벌점을 붙인다. 가상 계좌 비용은 그대로다."""

    def Reward(self, transition):
        base = super().Reward(transition)
        return base - 4.0 if transition.status == "filled" else base
