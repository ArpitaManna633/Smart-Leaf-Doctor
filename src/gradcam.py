"""Grad-CAM: shows WHERE in the leaf the CNN looked to make its decision."""

from __future__ import annotations

import cv2
import numpy as np
import torch


def grad_cam(model, tensor: torch.Tensor, class_index: int | None = None) -> np.ndarray:
    """Return a heatmap in [0, 1] with the spatial size of the last conv block."""
    model.eval()
    target_layer = model.features[-1]
    store: dict = {}

    def forward_hook(_module, _inputs, output):
        store["activations"] = output.detach()

        def tensor_hook(grad):
            store["gradients"] = grad.detach()

        output.register_hook(tensor_hook)

    handle = target_layer.register_forward_hook(forward_hook)
    try:
        with torch.enable_grad():
            tensor = tensor.clone().requires_grad_(True)
            logits = model(tensor)
            if class_index is None:
                class_index = int(logits.argmax(1).item())
            model.zero_grad()
            logits[0, class_index].backward()
    finally:
        handle.remove()

    activations = store["activations"][0]  # C,H,W
    gradients = store["gradients"][0]
    weights = gradients.mean(dim=(1, 2))
    cam = torch.relu((weights[:, None, None] * activations).sum(0)).numpy()
    if cam.max() > 0:
        cam = cam / cam.max()
    return cam


def overlay_heatmap(bgr: np.ndarray, cam: np.ndarray, alpha: float = 0.45) -> np.ndarray:
    height, width = bgr.shape[:2]
    heat = cv2.resize(cam, (width, height), interpolation=cv2.INTER_CUBIC)
    heat = np.clip(heat, 0, 1)
    colored = cv2.applyColorMap((heat * 255).astype(np.uint8), cv2.COLORMAP_JET)
    return cv2.addWeighted(bgr, 1 - alpha, colored, alpha, 0)
