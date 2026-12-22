import copy
import torch

class EMA:
    def __init__(self, beta, num_updates, init_beta, model, device):
        super().__init__()
        self.beta = beta
        self.step = 0
        self.num_updates = num_updates
        self.init_beta = init_beta
        self.ema_model = copy.deepcopy(model)
        self.ema_model = self.ema_model.to(device)
        self.ema_model.eval()

    def update(self, model):
        decay = min(self.beta, self.init_beta + self.step / self.num_updates)
        with torch.no_grad():
            for ema_params, model_params in zip(self.ema_model.parameters(), model.parameters()):
                torch.lerp(ema_params.data, model_params.data, 1 - decay, out=ema_params.data)

    def step_ema(self, model):
        self.update(model)
        self.step += 1
        
