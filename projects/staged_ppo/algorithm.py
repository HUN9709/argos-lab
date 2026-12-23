from argos_research_lab.tensor import PPOAlgorithm, StagedTrainer


class Algorithm(PPOAlgorithm):
    recurrent = False
    trainer = StagedTrainer
