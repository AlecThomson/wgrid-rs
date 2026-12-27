# Use a container

The containers have the Python package, and the C library in `/usr/local`:

| Image | GPUs | Systems |
|---|---|---|
| `ghcr.io/alecthomson/wgrid-rs:{version}` | NVIDIA | Linux on x86 and Arm |
| `ghcr.io/alecthomson/wgrid-rs:{version}-rocm` | AMD | Linux on x86 |

Replace `{version}` with one from the [list of releases](https://github.com/AlecThomson/wgrid-rs/releases), without the `v`.
Both images also run without a GPU.

With Docker, for NVIDIA:

```bash
docker run --rm --gpus all --volume "$PWD:/data" --workdir /data ghcr.io/alecthomson/wgrid-rs:{version} python3 image.py
```

With Apptainer, which most clusters have, for NVIDIA and AMD:

```bash
apptainer exec --nv docker://ghcr.io/alecthomson/wgrid-rs:{version} python3 image.py
```

```bash
apptainer exec --rocm docker://ghcr.io/alecthomson/wgrid-rs:{version}-rocm python3 image.py
```

Containers on macOS cannot use the GPU. Install the package instead.
