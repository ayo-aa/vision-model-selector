"""Minimal library usage; run from the repository after editable installation."""

from vision_model_selector import load_experiment_config, select_model
from vision_model_selector.report import render_markdown


config = load_experiment_config("configs/cifar10_matched.toml")
report = select_model(config)
print(render_markdown(report, config))

