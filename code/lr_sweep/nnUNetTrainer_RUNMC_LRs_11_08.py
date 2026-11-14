from nnunetv2.training.nnUNetTrainer.nnUNetTrainer import nnUNetTrainer

class nnUNetTrainer_RUNMC_LR001(nnUNetTrainer):
    def __init__(self, plans, configuration, fold, dataset_json,
                 device=None):
        super().__init__(plans, configuration, fold, dataset_json, device)
        self.num_epochs = 250
        self.initial_lr = 0.01

class nnUNetTrainer_RUNMC_LR0005(nnUNetTrainer):
    def __init__(self, plans, configuration, fold, dataset_json,
                 device=None):
        super().__init__(plans, configuration, fold, dataset_json, device)
        self.num_epochs = 250
        self.initial_lr = 0.005

class nnUNetTrainer_RUNMC_LR0001(nnUNetTrainer):
    def __init__(self, plans, configuration, fold, dataset_json,
                 device=None):
        super().__init__(plans, configuration, fold, dataset_json, device)
        self.num_epochs = 250
        self.initial_lr = 0.001
