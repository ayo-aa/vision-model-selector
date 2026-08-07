import importlib.util
import unittest


TORCH_AVAILABLE = importlib.util.find_spec("torch") is not None

if TORCH_AVAILABLE:
    import torch

    from vision_model_selector.torch_data import (
        DeterministicNoiseDataset,
        _CIFAR100_COARSE_GROUPS,
        _class_counts,
        _fine_to_coarse_metadata,
        _stratified_indices,
        build_dataset_bundle,
        build_loaders,
    )
    from vision_model_selector.training_config import DatasetPlan


@unittest.skipUnless(TORCH_AVAILABLE, "PyTorch optional dependency is not installed")
class TorchDataTests(unittest.TestCase):
    @staticmethod
    def cifar100_targets() -> list[int]:
        return [class_id for class_id in range(100) for _ in range(500)]

    def test_stratified_fractions_are_nested_and_validation_is_fixed(self) -> None:
        targets = self.cifar100_targets()
        full_train, full_validation = _stratified_indices(
            targets,
            train_size=45_000,
            validation_size=5_000,
            classes=100,
            seed=4771,
            data_fraction=1.0,
        )
        tenth_train, tenth_validation = _stratified_indices(
            targets,
            train_size=45_000,
            validation_size=5_000,
            classes=100,
            seed=4771,
            data_fraction=0.1,
        )

        self.assertEqual(len(full_train), 45_000)
        self.assertEqual(len(tenth_train), 4_500)
        self.assertEqual(full_validation, tenth_validation)
        self.assertLessEqual(set(tenth_train), set(full_train))
        self.assertEqual(set(full_train).isdisjoint(full_validation), True)
        self.assertEqual(set(_class_counts(targets, tenth_train, 100)), {45})

    def test_one_percent_fraction_is_as_balanced_as_integer_counts_allow(self) -> None:
        targets = self.cifar100_targets()
        train_indices, _ = _stratified_indices(
            targets,
            train_size=45_000,
            validation_size=5_000,
            classes=100,
            seed=4771,
            data_fraction=0.01,
        )

        counts = _class_counts(targets, train_indices, 100)
        self.assertEqual(len(train_indices), 450)
        self.assertLessEqual(max(counts) - min(counts), 1)
        self.assertGreater(min(counts), 0)

    def test_split_seed_changes_indices(self) -> None:
        targets = self.cifar100_targets()
        first = _stratified_indices(
            targets,
            train_size=45_000,
            validation_size=5_000,
            classes=100,
            seed=1,
        )
        second = _stratified_indices(
            targets,
            train_size=45_000,
            validation_size=5_000,
            classes=100,
            seed=2,
        )

        self.assertNotEqual(first, second)

    def test_fine_labels_have_complete_coarse_mapping(self) -> None:
        fine_names = sorted(
            fine_name
            for _, members in _CIFAR100_COARSE_GROUPS
            for fine_name in members
        )
        coarse_names, fine_to_coarse = _fine_to_coarse_metadata(fine_names)

        self.assertEqual(len(fine_names), 100)
        self.assertEqual(len(set(fine_names)), 100)
        self.assertEqual(len(coarse_names), 20)
        self.assertEqual(len(fine_to_coarse), 100)
        self.assertEqual(
            sorted(fine_to_coarse.count(coarse_id) for coarse_id in range(20)),
            [5] * 20,
        )

    def test_synthetic_bundle_stays_deterministic(self) -> None:
        plan = DatasetPlan(
            name="synthetic",
            root="datasets",
            classes=4,
            image_size=16,
            channels=3,
            train_samples=32,
            validation_samples=8,
            test_samples=8,
            split_seed=123,
        )
        first = build_dataset_bundle(plan)
        second = build_dataset_bundle(plan)

        first_image, first_label = first.test[3]
        second_image, second_label = second.test[3]
        self.assertEqual(first.split_id, second.split_id)
        self.assertEqual(first_label, second_label)
        self.assertTrue(torch.equal(first_image, second_image))
        self.assertFalse(any("random" in item for item in first.eval_transforms))

    def test_loaders_expose_resumable_train_generator(self) -> None:
        plan = DatasetPlan(
            name="synthetic",
            root="datasets",
            classes=4,
            image_size=16,
            channels=3,
            train_samples=32,
            validation_samples=8,
            test_samples=8,
        )
        loaders = build_loaders(
            build_dataset_bundle(plan),
            batch_size=4,
            eval_batch_size=8,
            num_workers=0,
            seed=99,
            device_type="cpu",
        )

        state = loaders.train_generator.get_state()
        self.assertIsInstance(loaders.train_generator, torch.Generator)
        self.assertEqual(loaders.train.batch_size, 4)
        self.assertEqual(loaders.validation.batch_size, 8)
        _ = iter(loaders.train)
        self.assertFalse(torch.equal(state, loaders.train_generator.get_state()))
        loaders.train_generator.set_state(state)
        self.assertTrue(torch.equal(state, loaders.train_generator.get_state()))

    def test_normalized_corruption_is_applied_and_clamped_in_pixel_space(self) -> None:
        base = torch.utils.data.TensorDataset(
            torch.zeros(1, 3, 2, 2),
            torch.tensor([0]),
        )
        corrupted = DeterministicNoiseDataset(
            base,
            severity=1.0,
            seed=17,
            normalization_mean=(0.5, 0.5, 0.5),
            normalization_std=(0.25, 0.25, 0.25),
        )

        first, _ = corrupted[0]
        second, _ = corrupted[0]
        self.assertTrue(torch.equal(first, second))
        self.assertGreaterEqual(float(first.min()), -2.0)
        self.assertLessEqual(float(first.max()), 2.0)


if __name__ == "__main__":
    unittest.main()
