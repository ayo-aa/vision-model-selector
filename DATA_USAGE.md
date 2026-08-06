# Data usage

## Current repository

No dataset, image, split file, label, trained checkpoint, or model weight is included. The example configuration contains synthetic illustrative metrics and must not be presented as a reproduced benchmark result.

The core package performs no network requests and has no automatic data-download behavior.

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

## Do not commit

- raw or processed datasets;
- course-provided archives or private URLs;
- model checkpoints;
- cached download directories;
- images without documented usage rights; or
- split files whose redistribution is prohibited.

