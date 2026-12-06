# Segmentation models

[hybrid.py](hybrid.py) builds the CNN and CNN–Swin model variants. It contains the encoder, feature projection, optional Swin processor, and full-resolution decoder. `build_model(ModelConfig)` returns a PyTorch module. The returned tensor has shape `N × C × H × W` and contains logits.

Set the variant, channel widths, transformer depth, and class vocabulary in the experiment YAML. Use `initialize=False` when you plan to load a complete checkpoint.
