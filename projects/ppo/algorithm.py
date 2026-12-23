from argos_research_lab.tensor import PPOAlgorithm, PPOTrainer


class Algorithm(PPOAlgorithm):
    recurrent = False
    trainer = PPOTrainer
