from argos_research_lab.tensor import PPOAlgorithm, PPOTrainer


class Algorithm(PPOAlgorithm):
    recurrent = True
    trainer = PPOTrainer
