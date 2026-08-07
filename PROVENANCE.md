# Provenance

## Clean implementation boundary

This repository independently reexpresses general machine-learning concepts previously explored in academic exercises:

- convolutional inductive bias and local receptive fields;
- image patch embeddings, class tokens, and transformer encoders;
- train-only augmentation versus deterministic evaluation; and
- activation/gradient variance propagation in ReLU networks.

No assignment notebook, instructor prose, private course data link, supplied test, output cell, or course-specific implementation has been copied into this repository. The package was designed as a new command-line decision tool with a separate API and research protocol.

## Conceptual sources to cite in research reports

- LeCun et al., gradient-based learning applied to document recognition.
- He et al., deep residual learning and rectifier-aware initialization.
- Dosovitskiy et al., *An Image is Worth 16x16 Words*.
- Hendrycks and Dietterich, benchmark corruptions and robustness.
- Guo et al., calibration of modern neural networks.

The repository does not contain text, figures, or code from those publications.

## M2 implementation and pretrained sources

The residual CNN, patch embedding, query/key/value attention, scaled dot-product
attention, transformer MLP, pre-normalized residual blocks, training loop,
metrics, checkpointing, and artifact pipeline are independently implemented
with PyTorch tensor and neural-network primitives. The custom ViT does not call
PyTorch's packaged multi-head attention or transformer encoder.

The separate transfer study declares `timm` model identifiers for ResNet10t and
DeiT-Tiny. Those pretrained ImageNet weights are third-party artifacts, not
original work. Run manifests record their provider version, model card URL,
declared license, pretraining dataset, and checksum. The DeiT loader maps the
checkpoint into the custom attention implementation and verifies feature parity
against the source implementation before fine-tuning. The transfer extra pins the
tested `timm` release, the loader rejects weights that do not match the reviewed
state digest, and resume rejects a changed pretrained-state provenance.

## Authorship

The repository is authored by Ayo Adetayo. The experimental claims are supported
by the checked-in configuration, provenance records, result bundles, and
reproducible analysis. Future collaborators should be credited by contribution.
All published claims remain the responsibility of the repository owner.

## Release checklist

- Confirm the source course permits public derivative work after the course concludes.
- Preserve this clean implementation rather than importing homework history.
- Cite external implementations consulted in future milestones.
- Confirm that each future contribution is compatible with the repository's MIT License.
- Do not claim framework primitives, pretrained weights, or third-party training recipes as original work.
