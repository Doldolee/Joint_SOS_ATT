# JointQ-JEPA

JointQ-JEPA estimates speed of sound (SoS) and attenuation (ATT) from one
plane wave of complex ultrasound IQ data. A complex attention block extracts IQ
features. The encoder adds log-envelope embeddings and processes 512 tokens
through 11 Transformer blocks. The decoder combines features from blocks
3, 6, 9 and 11 and predicts each property with its own boundary-guided head.

## Installation

Use Python 3.10 or newer with PyTorch for your platform. From the repository
root, run the following command.

```bash
python -m pip install -e .
```

## Data

We trained on the [Feigin simulation dataset (FSD)](https://huggingface.co/datasets/laughingrice/Ultrasound_planewave_sos_inversion)
and our in-house simulation dataset (ISD), modeled on the
[QUASOS Challenge](https://qulab.medphysics.wisc.edu/ieee-tuffc-quasos-challenge/).
We evaluated liver SoS on the [Stanford rat liver dataset (SRL)](https://doi.org/10.25452/figshare.plus.28291985.v1).

## Inference

The repository includes one [ISD sample](samples/isd_iq.npy) from phantom
`D10_C_L74_015` at 0°. It contains unnormalized `complex64` IQ with shape
`[1, 2048, 64]`.

```bash
jointq-jepa predict --experiment simulation --domain quasos \
  --input samples/isd_iq.npy --output outputs/isd.npy
```

For your own FSD data, use `--domain feigin`. For SRL, use
`--experiment rat_liver` and omit `--domain`.

The saved array has shape `[N, 2, 128, 256]` in frame, property, lateral
and depth order. Channel 0 is SoS in m/s. Channel 1 is ATT in dB/cm at
5 MHz. For rat liver validation, average SoS over each animal's ten frames,
all lateral positions and depths of 5–15 mm.

## Results from the paper

**Figure 2.** SoS and ATT reconstructions on FSD and ISD.

![Ground truth and reconstructions for two FSD and two ISD cases](figures/figure2.png)

**Figure 6.** Liver SoS estimates for 19 rats and examples from four animals.
The paper used leave-one-animal-out RMS. The released SRL inference code
normalizes each frame by its own RMS.

![Animal-level SoS distributions and paired B-mode images and SoS maps](figures/figure6.png)

## Train on simulation data

Save `complex64` IQ of shape `[N, 2048, 64]` in `iq.npy` and matching
`float32` maps in `target.npy` using the output shape and units above.

```text
data/
  feigin/
    train/   iq.npy   target.npy
    val/     iq.npy   target.npy
  quasos/
    train/   iq.npy   target.npy
    val/     iq.npy   target.npy
```

```bash
jointq-jepa pretrain --data data --run runs/experiment
jointq-jepa finetune --data data --run runs/experiment
jointq-jepa predict --experiment simulation --domain quasos \
  --checkpoint runs/experiment/best.pt --input samples/isd_iq.npy --output outputs/new.npy
```
