"""Repository paths, verified checkpoints and command-line entry point."""

import argparse
import hashlib
import json
from pathlib import Path


# Expected byte lengths and SHA-256 digests of the two release files.
RELEASE_WEIGHTS = {
    "simulation": (90_764_961, "d043da3908ebf10537074757345e0329d6ccac5ff3dbe89f51ff345a8e43410c"),
    "rat_liver": (90_750_082, "ca9149af920b6d433901dbca73a1bf138a6490726a20f276858f730e01e7ee34"),
}


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def project_root(root=None):
    candidates = [Path(root)] if root else [Path.cwd(), Path(__file__).resolve().parents[2]]
    for candidate in candidates:
        if (candidate / "configs/model.json").is_file() and (candidate / "configs/normalization.json").is_file():
            return candidate.resolve()
    raise FileNotFoundError("Pass --root with the path to the JointQ-JEPA checkout")


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def load_model(experiment, device="cpu", *, root=None, checkpoint=None):
    """Load a verified release checkpoint or a locally trained simulation model."""
    import torch
    from .models import JointQJEPA

    root = project_root(root)
    if experiment not in RELEASE_WEIGHTS:
        raise ValueError("Select simulation or rat_liver")
    if checkpoint is None:
        size, digest = RELEASE_WEIGHTS[experiment]
        checkpoint = root / "weights" / f"{experiment}_best.pt"
        if checkpoint.stat().st_size != size or sha256(checkpoint) != digest:
            raise ValueError(f"Unexpected checkpoint size or SHA-256: {checkpoint}")
    elif experiment != "simulation":
        raise ValueError("Custom checkpoints apply only to simulation")
    payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model = JointQJEPA(read_json(root / "configs/model.json"))
    model.load_state_dict(payload["model"], strict=True)
    return model.to(device).eval()


def main(argv=None):
    parser = argparse.ArgumentParser(description="JointQ-JEPA quantitative ultrasound")
    parser.add_argument("--root", type=Path, help="Path to the repository checkout")
    sub = parser.add_subparsers(dest="command", required=True)
    pred = sub.add_parser(
        "predict", help="Estimate physical maps from a NumPy IQ file",
        description="Rat liver IQ is normalized per frame. For simulation, select a domain or supply normalized IQ.",
    )
    pred.add_argument("--experiment", choices=tuple(RELEASE_WEIGHTS), required=True)
    pred.add_argument("--input", type=Path, required=True)
    pred.add_argument("--output", type=Path, required=True)
    norm = pred.add_mutually_exclusive_group()
    norm.add_argument("--domain", choices=["feigin", "quasos"], help="Simulation input RMS")
    norm.add_argument("--normalized-input", action="store_true", help="Simulation IQ already scaled")
    pred.add_argument("--checkpoint", type=Path, help="Local simulation best.pt override")
    pred.add_argument("--device", default="cpu")
    pred.add_argument("--batch-size", type=int, default=1)
    for stage in ("pretrain", "finetune"):
        train = sub.add_parser(stage, help=f"{stage.capitalize()} on simulation data")
        train.add_argument("--data", type=Path, required=True)
        train.add_argument("--run", type=Path, default=Path("runs/jointq"))
        train.add_argument("--device", default="cuda")
    args = parser.parse_args(argv)
    root = project_root(args.root)
    if args.command == "predict":
        import numpy as np
        from .inference import predict

        if args.input.resolve() == args.output.resolve():
            parser.error("Choose a different path for the output")
        try:
            maps = predict(
                np.load(args.input, mmap_mode="r", allow_pickle=False),
                args.experiment, domain=args.domain, normalized=args.normalized_input,
                device=args.device, batch_size=args.batch_size,
                checkpoint=args.checkpoint, root=root,
            )
        except ValueError as exc:
            parser.error(str(exc))
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("wb") as f:
            np.save(f, maps, allow_pickle=False)
        print(json.dumps({"experiment": args.experiment, "output": str(args.output),
                          "shape": maps.shape, "units": ["m/s", "dB/cm at 5 MHz"]}))
    else:
        from .train import train_stage

        train_stage(root, args.data, args.run, args.command, args.device)
