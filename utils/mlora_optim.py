"""Optimizer construction shared by the mLoRA training lifecycle.

Keeping this policy in one module mirrors LoDA's small, explicit helpers and
prevents first-task and incremental-task branches from drifting apart.
"""

from __future__ import annotations

from typing import Any, Tuple

import torch
from torch import optim

from sam import SAM
from utils.schedulers import CosineSchedule


def split_trainable_parameters(model: torch.nn.Module) -> Tuple[list, list]:
    """Return ``(lora, other)`` trainable parameter lists."""
    lora, other = [], []
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        (lora if "lora" in name.lower() else other).append(parameter)
    return lora, other


def build_optimizer(
    model: torch.nn.Module,
    args: dict[str, Any],
    *,
    epochs: int,
    lr: float,
    weight_decay: float,
):
    """Build the optimizer and cosine schedule for one task.

    The public mLoRA options and per-task schedules are unchanged. SAM retains
    its historical use of ``args['weight_decay']`` for every task.
    """
    name = str(args.get("optim", "sgd")).lower()
    lora, other = split_trainable_parameters(model)
    groups = [
        {"params": lora, "lr": lr, "momentum": 0.9, "weight_decay": weight_decay},
        {"params": other, "lr": lr, "momentum": 0.9, "weight_decay": weight_decay},
    ]
    groups = [group for group in groups if group["params"]]
    if not groups:
        raise RuntimeError("mLoRA has no trainable parameters")

    if name == "sgd":
        optimizer = optim.SGD(groups)
        scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=0)
    elif name == "adam":
        optimizer = optim.Adam(groups, betas=(0.9, 0.999))
        scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=0)
    elif name == "sam":
        optimizer = SAM(
            model.named_parameters(),
            torch.optim.SGD,
            lr=lr,
            momentum=0.9,
            rho=float(args["rho"]),
            weight_decay=args["weight_decay"],
            adaptive=True,
        )
        scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=0)
    elif name in {"muon", "muonp"}:
        if name == "muonp":
            from muonp import SingleDeviceMuonPWithAuxAdam as Muon
        elif args.get("muon_aux_optim", "adam") == "sgd":
            from muon import SingleDeviceMuonWithAuxSGD as Muon
        else:
            from muon import SingleDeviceMuonWithAuxAdam as Muon

        muon_params, aux_params = [], []
        for parameter_name, parameter in model.named_parameters():
            if not parameter.requires_grad:
                continue
            is_head = any(token in parameter_name for token in ("classifier", "head", "fc"))
            (muon_params if parameter.ndim >= 2 and not is_head else aux_params).append(parameter)
        muon_groups = []
        if muon_params:
            muon_groups.append(
                {
                    "params": muon_params,
                    "use_muon": True,
                    "lr": lr,
                    "momentum": 0.95,
                    "weight_decay": weight_decay,
                }
            )
        if aux_params:
            aux_name = args.get("muon_aux_optim", "adam")
            if aux_name not in {"adam", "sgd"}:
                raise ValueError("muon_aux_optim must be 'adam' or 'sgd'")
            aux = {
                "params": aux_params,
                "use_muon": False,
                "lr": 1e-3,
                "weight_decay": weight_decay,
            }
            if aux_name == "sgd":
                if name != "muon":
                    raise ValueError("SGD auxiliary optimizer requires optim=muon")
                aux.update(
                    lr=float(args.get("muon_aux_lr", 0.005)),
                    momentum=0.9,
                    nesterov=bool(args.get("nesterov", False)),
                )
            else:
                aux.update(betas=(0.9, 0.95))
            muon_groups.append(aux)
        optimizer = Muon(muon_groups)
        scheduler = CosineSchedule(optimizer=optimizer, K=epochs)
    else:
        raise ValueError(f"Unsupported mLoRA optimizer: {name}")
    return optimizer, scheduler
