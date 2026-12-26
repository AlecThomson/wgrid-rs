# The Python package and the C library, from the files that CD builds.
#
# NVIDIA needs nothing else, as its driver comes from the host. For AMD, the base has to contain ROCm.
ARG BASE=python:3.14-slim
FROM ${BASE}
LABEL org.opencontainers.image.source=https://github.com/AlecThomson/wgrid-rs
LABEL org.opencontainers.image.licenses=GPL-3.0-or-later
ENV ROCM_PATH=/opt/rocm
RUN --mount=from=astral/uv:0.11,source=/uv,target=/uv --mount=target=/packages \
    /uv pip install --system --break-system-packages --no-cache \
        /packages/wgridrs-*-manylinux_2_34_$(uname -m).whl \
    && tar --extract --file /packages/wgridrs-linux-$(uname -m).tar.gz \
        --directory /usr/local --strip-components 1 \
    && ldconfig
