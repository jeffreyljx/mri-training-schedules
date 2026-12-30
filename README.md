# Learning-rate schedules for Alzheimer’s classification from MRI

This study compares a constant learning rate with cosine decay for a 20-channel ResNet-18 trained on structural brain MRI. Both runs use the same starting weights, training order and 30-epoch budget. The notebook selects the checkpoint with the highest validation macro-F1 across subjects.

## Entry point

Open the [training notebook](AoE_Package/notebooks/AD_Classification_LR_Study.ipynb). The notebook contains the dataset checks, subject split, training-only normalization, data loaders, optimizer and schedules, training loop, checkpoint selection, and held-out evaluation. `AoE_Package/training_utils.py` supplies checkpoint and random-state helpers. The model registry and its implementations are in `AoE_Package/models/`.

## Run the reported experiment

1. Clone this repository. From its root, run `python -m pip install -r AoE_Package/requirements.txt` in your notebook environment.
2. Use your existing course dataset. Set `DATA_ROOT_OVERRIDE` to the approved AD data folder containing `labels.csv`, `dataset_info.json`, and the scan arrays, or use the notebook’s standard course Drive layout. If needed, set `PACKAGE_ROOT_OVERRIDE` to the `AoE_Package` directory in this checkout. To keep training outputs together, set `OUTPUT_ROOT_OVERRIDE` to the same output directory for both runs.
3. Keep `MODEL_NAME = "resnet18"`, `INITIALIZATION = "fresh"`, and `SEED = 1102`. In a fresh kernel set `RUN_TRAINING = True` and `RUN_EVALUATION = False`, choose `LR_SCHEDULE = "constant"`, then run all cells. Repeat from a fresh kernel with `LR_SCHEDULE = "cosine"`. The notebook supplies the remaining defaults and compares both runs on validation. The original comparison selected the constant-rate model at epoch 7.
4. If reproducing the one-time held-out evaluation, follow the final evaluation section in the notebook. The original run configurations and software versions are recorded in [constant.json](run_configs/constant.json) and [cosine.json](run_configs/cosine.json).

## Use the MLP baseline

Set `MODEL_NAME = "mlp"` and keep `INITIALIZATION = "fresh"` in the same notebook. The MLP defined in `AoE_Package/models/mlp.py` has hidden layers of 128 and 64 units. This setting starts a separate experiment in its own output directory. The Alzheimer’s project results in the presentation came from the ResNet-18 setting.

Both architectures support fresh initialization without pretrained weights. The enclosed ImageNet manifest is used by the notebook to recognize the package directory. The data must be supplied separately.
