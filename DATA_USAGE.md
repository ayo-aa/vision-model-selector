# Data usage

## Current repository

No dataset, image, split file, label, trained checkpoint, or model weight is included. The CIFAR-10 example configuration contains synthetic illustrative metrics and must not be presented as a reproduced benchmark result. The **reports/** directory separately contains aggregate metrics and provenance from the verified CIFAR-100 random-initialization runs; it contains no source images or model weights.

The core selector performs no network requests. The optional training CLI downloads
CIFAR-100 only when the user passes `--download` or sets `data.download = true` in
an inspected training configuration. Pretrained transfer runs also retrieve the
declared model checkpoint through `timm`; the resolved model identifier, source,
license, and state checksum are recorded in the run manifest.

## Research runs

Before adding a dataset adapter:

1. Read and record the dataset license and terms of use.
2. Download data from its authorized source.
3. Keep raw data outside Git.
4. Store checksums, version identifiers, and permitted split indices rather than redistributing samples.
5. Document preprocessing, exclusions, and class distributions.
6. Check whether generated corruptions or derived artifacts may be redistributed.
7. Remove faces, personal data, or sensitive attributes when the task does not require them.

## Example CIFAR configuration

`configs/cifar10_matched.toml` is a schema demonstration only. It names CIFAR-10 to make the protocol concrete but does not download or redistribute CIFAR-10. Replace the illustrative candidate measurements with values from verified runs and add the dataset’s official citation and license details to the resulting report.

## CIFAR-100 training adapter

The full M2 research configurations use the official CIFAR-100 train/test split through
`torchvision.datasets.CIFAR100`. The adapter creates a deterministic,
class-stratified 45,000/5,000 train/validation split from the official training
set and leaves the official 10,000-image test set for final evaluation. Raw
images remain in the ignored `data/` directory. The run manifest records split
fingerprints, per-class counts, fine labels, coarse superclasses, normalization,
and whether download permission was granted. The short test plans intentionally use
small, truncated subsets; their outputs are marked unpublishable and cannot be
aggregated.

Official source and integrity metadata:

- dataset page and citation request: <https://www.cs.toronto.edu/~kriz/cifar.html>;
- Python archive: <https://www.cs.toronto.edu/~kriz/cifar-100-python.tar.gz>;
- archive MD5: `eb9058c3a382ffc7106e4002c42a8d85`;
- extracted train/test MD5s: `16019d7e3df5f24257cddd939b257f8d` and
  `f0ef6b0ae62326f3e7ffdfab6717acfc`; and
- citation: Alex Krizhevsky, *Learning Multiple Layers of Features from Tiny
  Images* (2009).

The official dataset page does not state a redistribution license. This repository
therefore downloads through the published source, records integrity metadata, and
does not redistribute images. Recheck applicable terms before publishing derived data.

## Do not commit

- raw or processed datasets;
- course-provided archives or private URLs;
- model checkpoints;
- cached download directories;
- images without documented usage rights; or
- split files whose redistribution is prohibited.
