"""Predicts the visibilities of one source and images them."""

import numpy as np
import wgridrs

# Baselines on a spiral, of up to 3 km.
rows = np.arange(1000)
length = 3.0 * rows
uvw = np.stack([length * np.cos(2.4 * rows), length * np.sin(2.4 * rows), 0.1 * length], axis=1)
frequencies = np.array([1.0e9, 1.1e9, 1.2e9, 1.3e9])

pixel_size = np.radians(5 / 3600)
baselines = wgridrs.Baselines(uvw, frequencies)
geometry = wgridrs.Image((512, 512), (pixel_size, pixel_size))
plan = wgridrs.plan(baselines, geometry, epsilon=1e-4)

model = np.zeros(plan.image_shape, np.float32)
model[300, 200] = 2
visibilities = wgridrs.degrid(plan, model)

image = wgridrs.grid(plan, visibilities) / visibilities.size

print(f"Flux at the source: {image[300, 200]:.3f}")
