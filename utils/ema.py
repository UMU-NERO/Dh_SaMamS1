# utils/ema.py
"""
Exponential Moving Average for model weights
"""

import torch
import torch.nn as nn
from copy import deepcopy


class ModelEma:
    """
    Exponential Moving Average of model weights

    Usage:
        model = MyModel()
        ema = ModelEma(model, decay=0.999)

        # During training
        for data in dataloader:
            loss = model(data)
            loss.backward()
            optimizer.step()
            ema.update(model)

        # For evaluation
        ema.apply_shadow(model)  # Apply EMA weights
        evaluate(model)
        ema.restore(model)  # Restore original weights
    """

    def __init__(self, model, decay=0.9999, device=None):
        """
        Args:
            model: model to track
            decay: EMA decay factor
            device: device for shadow weights
        """
        self.decay = decay
        self.device = device

        # Create shadow copy
        self.shadow = deepcopy(model)
        self.shadow.eval()

        # Alias for compatibility
        self.ema = self.shadow

        for param in self.shadow.parameters():
            param.requires_grad = False

        # Backup for restore
        self.backup = {}

    def update(self, model):
        """Update shadow weights"""
        with torch.no_grad():
            for shadow_param, model_param in zip(
                    self.shadow.parameters(), model.parameters()
            ):
                if self.device:
                    model_param = model_param.to(self.device)

                shadow_param.data.mul_(self.decay).add_(
                    model_param.data, alpha=1 - self.decay
                )

    def apply_shadow(self, model):
        """Apply shadow weights to model (backup original)"""
        self.backup = {}
        for name, param in model.named_parameters():
            self.backup[name] = param.data.clone()

            shadow_param = dict(self.shadow.named_parameters())[name]
            param.data.copy_(shadow_param.data)

    def restore(self, model):
        """Restore original weights from backup"""
        for name, param in model.named_parameters():
            if name in self.backup:
                param.data.copy_(self.backup[name])
        self.backup = {}

    def state_dict(self):
        """Get state dict for saving"""
        return {
            'decay': self.decay,
            'shadow': self.shadow.state_dict()
        }

    def load_state_dict(self, state_dict):
        """Load state dict"""
        self.decay = state_dict['decay']
        self.shadow.load_state_dict(state_dict['shadow'])


class ModelEmaV2(nn.Module):
    """
    Model EMA V2 - as a nn.Module for easier saving/loading
    """

    def __init__(self, model, decay=0.9999, updates=0):
        super().__init__()

        self.module = deepcopy(model)
        self.module.eval()

        # Alias for compatibility
        self.ema = self.module

        for p in self.module.parameters():
            p.requires_grad = False

        self.decay = decay
        self.updates = updates

    def update(self, model):
        """Update EMA weights"""
        with torch.no_grad():
            self.updates += 1

            # Warmup decay
            d = self.decay * (1 - torch.exp(torch.tensor(-self.updates / 2000.0))).item()

            model_dict = model.state_dict()
            ema_dict = self.module.state_dict()

            for k, v in model_dict.items():
                if v.dtype.is_floating_point:
                    ema_dict[k].mul_(d).add_(v, alpha=1 - d)

    def forward(self, *args, **kwargs):
        return self.module(*args, **kwargs)