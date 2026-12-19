"""JEPA pretraining and supervised joint fine-tuning on simulation arrays."""

import math
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from .data import DOMAINS, SimulationDataset, TrainingEpoch
from .loss import regression_loss
from .models import DenseDeepJEPA, JointQJEPA
from .util import read_json


def make_optimizer(model, cfg):
    groups = {True: [], False: []}
    for name, parameter in model.named_parameters():
        if parameter.requires_grad:
            groups[parameter.ndim > 1 and not name.endswith("bias")].append(parameter)
    return torch.optim.AdamW(
        [{"params": groups[True], "weight_decay": cfg["weight_decay"]},
         {"params": groups[False], "weight_decay": 0.0}],
        lr=cfg["lr"], betas=(0.9, 0.95),
    )


def learning_rate(base, position, recipe):
    warmup, epochs = recipe["warmup_epochs"], recipe["epochs"]
    if position <= warmup:
        return base * position / warmup
    progress = (position - warmup) / (epochs - warmup)
    return base * 0.5 * (1 + math.cos(math.pi * progress))


def save_checkpoint(path, payload):
    partial = path.with_suffix(".partial")
    torch.save(payload, partial)
    partial.replace(path)


def batches(dataset, cfg, device):
    return DataLoader(dataset, batch_size=cfg["microbatch"], num_workers=cfg["workers"],
                      pin_memory=device.type == "cuda", shuffle=False)


@torch.inference_mode()
def validate(model, datasets, cfg, device):
    """Equal domains and equal properties, in normalized units."""
    model.eval()
    scores = []
    for dataset in datasets.values():
        total = torch.zeros((), device=device, dtype=torch.float64)
        count = 0
        for row in batches(dataset, cfg, device):
            iq = torch.view_as_real(row["iq"].to(device)).permute(0, 3, 1, 2).contiguous()
            target = row["target"].to(device)
            total += (model(iq) - target).abs().sum(dtype=torch.float64)
            count += target.numel()
        scores.append(total.item() / count)
    if not all(math.isfinite(score) for score in scores):
        raise FloatingPointError("Nonfinite validation error")
    return sum(scores) / len(scores)


def train_stage(root, data, run, stage, device="cuda"):
    root, run, device = Path(root), Path(run), torch.device(device)
    cfg = read_json(root / "configs/train.json")
    model_cfg = read_json(root / "configs/model.json")
    norm = read_json(root / "configs/normalization.json")
    if stage not in ("pretrain", "finetune") or cfg["finetune"]["reconstruction"] != "mse":
        raise ValueError("Expected pretrain or finetune with MSE reconstruction")
    ssl = stage == "pretrain"
    recipe = cfg[stage]
    seed, epochs, accum = cfg["seed"], recipe["epochs"], cfg["accumulate"]
    if min(epochs, accum, cfg["microbatch"], cfg["finetune"]["validate_every"]) < 1:
        raise ValueError("Training counts must be positive")
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable. For a small CPU run pass --device cpu")
    torch.manual_seed(seed)
    run.mkdir(parents=True, exist_ok=True)
    encoder_path = run / "student.pt"
    output = encoder_path if ssl else run / "best.pt"
    if output.exists():
        raise FileExistsError(f"Use a new run directory to preserve {output}")
    train = {d: SimulationDataset(data, d, "train", norm, supervised=not ssl) for d in DOMAINS}
    if ssl:
        model = DenseDeepJEPA(model_cfg, cfg["mask"])
    else:
        val = {d: SimulationDataset(data, d, "val", norm) for d in DOMAINS}
        model = JointQJEPA(model_cfg)
        student = torch.load(encoder_path, map_location="cpu", weights_only=True)
        model.encoder.load_state_dict(student["student"], strict=True)
    model.to(device)
    optimizer = make_optimizer(model, cfg)
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    best, updates = math.inf, 0
    for epoch in range(epochs):
        dataset = TrainingEpoch(train, seed, epoch)
        loader = batches(dataset, cfg, device)
        steps = len(loader)
        total_updates = epochs * math.ceil(steps / accum)
        model.train()
        optimizer.zero_grad(set_to_none=True)
        running = torch.zeros((), device=device)
        for i, batch in enumerate(loader):
            pos = epoch + (i + 1) / steps
            for group in optimizer.param_groups:
                group["lr"] = learning_rate(cfg["lr"], pos, recipe)
            x = batch["input"].to(device)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                if ssl:
                    model.set_progress(updates / total_updates)
                    loss = model(x)["loss"]
                else:
                    loss, _ = regression_loss(model.forward_with_edges(x), batch["target"].to(device), cfg)
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite training loss")
            start = (i // accum) * accum * cfg["microbatch"]
            window = min(accum * cfg["microbatch"], len(dataset) - start)
            (loss * len(x) / window).backward()
            running += loss.detach() * len(x)
            if (i + 1) % accum == 0 or i + 1 == steps:
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["clip_grad"])
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                updates += 1
                if ssl:
                    model.update_teacher(0.996 + 0.004 * pos / epochs)
        print(f"{stage} epoch {epoch + 1}/{epochs} loss {running.item()/len(dataset):.6f}", flush=True)
        if not ssl and (epoch == 0 or (epoch + 1) % recipe["validate_every"] == 0 or epoch + 1 == epochs):
            score = validate(model, val, cfg, device)
            print(f"Validation normalized MAE {score:.6f}", flush=True)
            if score < best:
                best = score
                save_checkpoint(output, {"model": model.state_dict(), "epoch": epoch + 1,
                                         "validation_mae": score, "train_config": cfg})
    if ssl:
        save_checkpoint(output, {"student": model.student.state_dict(), "epoch": epochs})
    return output
