"""
Optimizers module - Custom optimizers and schedulers
PyTorch equivalent of fastai's optimizers
"""

import torch
from torch.optim import Optimizer
from torch.optim.lr_scheduler import _LRScheduler
import math
from typing import List, Tuple, Optional, Callable


# ============================================================================
# Custom Optimizers
# ============================================================================

class LARS(Optimizer):
    """
    Layer-wise Adaptive Rate Scaling optimizer.
    Useful for large batch training.

    Paper: "Large Batch Training of Convolutional Networks"
    """

    def __init__(
        self,
        params,
        lr: float = 1.0,
        momentum: float = 0.9,
        weight_decay: float = 0.0001,
        trust_coefficient: float = 0.001,
        eps: float = 1e-8
    ):
        defaults = dict(
            lr=lr,
            momentum=momentum,
            weight_decay=weight_decay,
            trust_coefficient=trust_coefficient,
            eps=eps
        )
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            for p in group['params']:
                if p.grad is None:
                    continue

                grad = p.grad
                if group['weight_decay'] != 0:
                    grad = grad.add(p, alpha=group['weight_decay'])

                # LARS scaling
                p_norm = p.norm()
                g_norm = grad.norm()

                if p_norm > 0 and g_norm > 0:
                    local_lr = group['trust_coefficient'] * p_norm / (g_norm + group['eps'])
                else:
                    local_lr = 1.0

                # Momentum
                if group['momentum'] != 0:
                    param_state = self.state[p]
                    if 'momentum_buffer' not in param_state:
                        buf = param_state['momentum_buffer'] = torch.clone(grad).detach()
                    else:
                        buf = param_state['momentum_buffer']
                        buf.mul_(group['momentum']).add_(grad)
                    grad = buf

                p.add_(grad, alpha=-group['lr'] * local_lr)

        return loss


class LAMB(Optimizer):
    """
    Layer-wise Adaptive Moments optimizer for Batch training.
    Combines LARS with Adam.

    Paper: "Large Batch Optimization for Deep Learning"
    """

    def __init__(
        self,
        params,
        lr: float = 1e-3,
        betas: Tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-6,
        weight_decay: float = 0.0,
        adam: bool = False
    ):
        defaults = dict(lr=lr, betas=betas, eps=eps, weight_decay=weight_decay, adam=adam)
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            for p in group['params']:
                if p.grad is None:
                    continue

                grad = p.grad
                if grad.is_sparse:
                    raise RuntimeError('LAMB does not support sparse gradients')

                state = self.state[p]

                # State initialization
                if len(state) == 0:
                    state['step'] = 0
                    state['exp_avg'] = torch.zeros_like(p)
                    state['exp_avg_sq'] = torch.zeros_like(p)

                exp_avg, exp_avg_sq = state['exp_avg'], state['exp_avg_sq']
                beta1, beta2 = group['betas']

                state['step'] += 1

                # Decay the first and second moment running average coefficient
                exp_avg.mul_(beta1).add_(grad, alpha=1 - beta1)
                exp_avg_sq.mul_(beta2).addcmul_(grad, grad, value=1 - beta2)

                # Bias correction
                bias_correction1 = 1 - beta1 ** state['step']
                bias_correction2 = 1 - beta2 ** state['step']

                # Adam update
                adam_step = exp_avg / bias_correction1 / (
                    (exp_avg_sq / bias_correction2).sqrt() + group['eps']
                )

                if group['weight_decay'] != 0:
                    adam_step.add_(p, alpha=group['weight_decay'])

                # LAMB trust ratio
                if group['adam']:
                    trust_ratio = 1.0
                else:
                    weight_norm = p.norm()
                    adam_norm = adam_step.norm()
                    if weight_norm > 0 and adam_norm > 0:
                        trust_ratio = weight_norm / adam_norm
                    else:
                        trust_ratio = 1.0

                p.add_(adam_step, alpha=-group['lr'] * trust_ratio)

        return loss


class Lookahead(Optimizer):
    """
    Lookahead optimizer wrapper.
    Wraps another optimizer and performs slow weights update.

    Paper: "Lookahead Optimizer: k steps forward, 1 step back"
    """

    def __init__(self, base_optimizer: Optimizer, k: int = 5, alpha: float = 0.5):
        self.optimizer = base_optimizer
        self.k = k
        self.alpha = alpha
        self.param_groups = self.optimizer.param_groups
        self.state = defaultdict(dict)

        # Initialize slow weights
        for group in self.param_groups:
            for p in group['params']:
                self.state[p]['slow_buffer'] = torch.clone(p.data)

        self._step_count = 0

    def step(self, closure=None):
        loss = self.optimizer.step(closure)
        self._step_count += 1

        if self._step_count >= self.k:
            self._step_count = 0
            # Update slow weights
            for group in self.param_groups:
                for p in group['params']:
                    slow = self.state[p]['slow_buffer']
                    slow.add_(p.data - slow, alpha=self.alpha)
                    p.data.copy_(slow)

        return loss

    def zero_grad(self):
        self.optimizer.zero_grad()


class RAdam(Optimizer):
    """
    Rectified Adam optimizer.

    Paper: "On the Variance of the Adaptive Learning Rate and Beyond"
    """

    def __init__(
        self,
        params,
        lr: float = 1e-3,
        betas: Tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 0
    ):
        defaults = dict(lr=lr, betas=betas, eps=eps, weight_decay=weight_decay)
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            for p in group['params']:
                if p.grad is None:
                    continue

                grad = p.grad
                if grad.is_sparse:
                    raise RuntimeError('RAdam does not support sparse gradients')

                state = self.state[p]

                # State initialization
                if len(state) == 0:
                    state['step'] = 0
                    state['exp_avg'] = torch.zeros_like(p)
                    state['exp_avg_sq'] = torch.zeros_like(p)

                exp_avg, exp_avg_sq = state['exp_avg'], state['exp_avg_sq']
                beta1, beta2 = group['betas']

                state['step'] += 1

                if group['weight_decay'] != 0:
                    grad = grad.add(p, alpha=group['weight_decay'])

                # Decay the first and second moment running average coefficient
                exp_avg.mul_(beta1).add_(grad, alpha=1 - beta1)
                exp_avg_sq.mul_(beta2).addcmul_(grad, grad, value=1 - beta2)

                # Bias correction
                bias_correction1 = 1 - beta1 ** state['step']
                bias_correction2 = 1 - beta2 ** state['step']

                # Maximum length of the approximated SMA
                rho_inf = 2 / (1 - beta2) - 1
                rho_t = rho_inf - 2 * state['step'] * (beta2 ** state['step']) / bias_correction2

                # Variance rectification
                if rho_t > 5:
                    rect = math.sqrt(
                        (rho_t - 4) * (rho_t - 2) * rho_inf /
                        ((rho_inf - 4) * (rho_inf - 2) * rho_t)
                    )
                    step_size = group['lr'] * rect / bias_correction1
                    denom = (exp_avg_sq.sqrt() / math.sqrt(bias_correction2)).add_(group['eps'])
                    p.addcdiv_(exp_avg, denom, value=-step_size)
                else:
                    step_size = group['lr'] / bias_correction1
                    p.add_(exp_avg, alpha=-step_size)

        return loss


from collections import defaultdict


# ============================================================================
# Learning Rate Schedulers
# ============================================================================

class OneCycleLR(_LRScheduler):
    """
    1cycle learning rate policy.
    PyTorch equivalent of fastai's fit_one_cycle.

    Note: PyTorch has this built-in, but this is a reference implementation.
    """

    def __init__(
        self,
        optimizer: Optimizer,
        max_lr: float,
        total_steps: int,
        pct_start: float = 0.3,
        anneal_strategy: str = 'cos',
        div_factor: float = 25.0,
        final_div_factor: float = 1e4,
        last_epoch: int = -1
    ):
        self.max_lr = max_lr
        self.total_steps = total_steps
        self.pct_start = pct_start
        self.anneal_strategy = anneal_strategy
        self.div_factor = div_factor
        self.final_div_factor = final_div_factor

        self.initial_lr = max_lr / div_factor
        self.final_lr = max_lr / final_div_factor
        self.step_up = int(total_steps * pct_start)
        self.step_down = total_steps - self.step_up

        super().__init__(optimizer, last_epoch)

    def get_lr(self):
        step = self.last_epoch

        if step < self.step_up:
            # Warmup phase
            pct = step / self.step_up
            lr = self._anneal(self.initial_lr, self.max_lr, pct)
        else:
            # Annealing phase
            pct = (step - self.step_up) / self.step_down
            lr = self._anneal(self.max_lr, self.final_lr, pct)

        return [lr for _ in self.base_lrs]

    def _anneal(self, start: float, end: float, pct: float) -> float:
        if self.anneal_strategy == 'cos':
            return end + (start - end) * (1 + math.cos(math.pi * pct)) / 2
        else:  # linear
            return start + (end - start) * pct


class FlatCosAnnealScheduler(_LRScheduler):
    """
    Flat then cosine annealing schedule.
    Keeps LR constant for first portion, then cosine anneal.
    """

    def __init__(
        self,
        optimizer: Optimizer,
        total_steps: int,
        pct_start: float = 0.7,
        last_epoch: int = -1
    ):
        self.total_steps = total_steps
        self.pct_start = pct_start
        self.flat_steps = int(total_steps * pct_start)
        super().__init__(optimizer, last_epoch)

    def get_lr(self):
        step = self.last_epoch

        if step < self.flat_steps:
            return self.base_lrs
        else:
            pct = (step - self.flat_steps) / (self.total_steps - self.flat_steps)
            return [
                lr * (1 + math.cos(math.pi * pct)) / 2
                for lr in self.base_lrs
            ]


class WarmupScheduler(_LRScheduler):
    """Linear warmup scheduler"""

    def __init__(
        self,
        optimizer: Optimizer,
        warmup_steps: int,
        after_scheduler: _LRScheduler = None,
        last_epoch: int = -1
    ):
        self.warmup_steps = warmup_steps
        self.after_scheduler = after_scheduler
        self.finished_warmup = False
        super().__init__(optimizer, last_epoch)

    def get_lr(self):
        if self.last_epoch < self.warmup_steps:
            return [
                base_lr * (self.last_epoch + 1) / self.warmup_steps
                for base_lr in self.base_lrs
            ]
        else:
            if not self.finished_warmup:
                self.finished_warmup = True
                if self.after_scheduler:
                    self.after_scheduler.base_lrs = self.base_lrs

            if self.after_scheduler:
                return self.after_scheduler.get_lr()
            return self.base_lrs


class CosineAnnealingWithWarmRestarts(_LRScheduler):
    """
    Cosine annealing with warm restarts (SGDR).

    Paper: "SGDR: Stochastic Gradient Descent with Warm Restarts"
    """

    def __init__(
        self,
        optimizer: Optimizer,
        T_0: int,
        T_mult: int = 1,
        eta_min: float = 0,
        last_epoch: int = -1
    ):
        self.T_0 = T_0
        self.T_mult = T_mult
        self.eta_min = eta_min
        self.T_cur = 0
        self.T_i = T_0
        super().__init__(optimizer, last_epoch)

    def get_lr(self):
        return [
            self.eta_min + (base_lr - self.eta_min) *
            (1 + math.cos(math.pi * self.T_cur / self.T_i)) / 2
            for base_lr in self.base_lrs
        ]

    def step(self, epoch=None):
        if epoch is None:
            epoch = self.last_epoch + 1
            self.T_cur += 1
            if self.T_cur >= self.T_i:
                self.T_cur = 0
                self.T_i *= self.T_mult
        else:
            if epoch >= self.T_0:
                if self.T_mult == 1:
                    self.T_cur = epoch % self.T_0
                else:
                    n = int(math.log((epoch / self.T_0 * (self.T_mult - 1) + 1), self.T_mult))
                    self.T_cur = epoch - self.T_0 * (self.T_mult ** n - 1) / (self.T_mult - 1)
                    self.T_i = self.T_0 * self.T_mult ** n
            else:
                self.T_cur = epoch
                self.T_i = self.T_0

        self.last_epoch = epoch
        for param_group, lr in zip(self.optimizer.param_groups, self.get_lr()):
            param_group['lr'] = lr


# ============================================================================
# Utility Functions
# ============================================================================

def get_optimizer(
    model: torch.nn.Module,
    name: str = 'adamw',
    lr: float = 1e-3,
    weight_decay: float = 0.01,
    **kwargs
) -> Optimizer:
    """
    Get optimizer by name.

    Args:
        model: The model
        name: Optimizer name ('adam', 'adamw', 'sgd', 'lars', 'lamb', 'radam')
        lr: Learning rate
        weight_decay: Weight decay
        **kwargs: Additional optimizer arguments
    """
    params = model.parameters()

    optimizers = {
        'adam': torch.optim.Adam,
        'adamw': torch.optim.AdamW,
        'sgd': torch.optim.SGD,
        'lars': LARS,
        'lamb': LAMB,
        'radam': RAdam,
    }

    if name.lower() not in optimizers:
        raise ValueError(f"Unknown optimizer: {name}")

    opt_class = optimizers[name.lower()]

    if name.lower() == 'sgd':
        return opt_class(params, lr=lr, weight_decay=weight_decay,
                        momentum=kwargs.get('momentum', 0.9))
    else:
        return opt_class(params, lr=lr, weight_decay=weight_decay, **kwargs)


def split_params(
    model: torch.nn.Module,
    split_at: int = None
) -> List[dict]:
    """
    Split model parameters into groups for discriminative learning rates.

    Args:
        model: The model
        split_at: Index to split (default: split into 3 groups)

    Returns:
        List of parameter group dicts
    """
    children = list(model.children())
    n = len(children)

    if split_at is None:
        splits = [n // 3, 2 * n // 3, n]
    else:
        splits = [split_at, n]

    groups = []
    prev = 0
    for s in splits:
        params = []
        for child in children[prev:s]:
            params.extend(child.parameters())
        if params:
            groups.append({'params': params})
        prev = s

    return groups


def set_bn_eval(model: torch.nn.Module):
    """Set batch normalization layers to eval mode"""
    for module in model.modules():
        if isinstance(module, (torch.nn.BatchNorm1d, torch.nn.BatchNorm2d, torch.nn.BatchNorm3d)):
            module.eval()


def freeze_bn(model: torch.nn.Module):
    """Freeze batch normalization layers"""
    for module in model.modules():
        if isinstance(module, (torch.nn.BatchNorm1d, torch.nn.BatchNorm2d, torch.nn.BatchNorm3d)):
            module.eval()
            for param in module.parameters():
                param.requires_grad = False
