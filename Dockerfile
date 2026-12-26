# docker run --gpus all -v photo2avatar:/data -v "$PWD":/work ghcr.io/cigdem-gokdas/photo2avatar build me.jpg
FROM ubuntu:22.04
LABEL org.opencontainers.image.source="https://github.com/cigdem-gokdas/photo2avatar" \
      org.opencontainers.image.description="One photo to a rigged, talking 3D avatar" \
      org.opencontainers.image.licenses="MIT"
RUN apt-get update -q && apt-get install -qy --no-install-recommends ca-certificates curl
WORKDIR /app
COPY . .
# Blender, MPFB with its CC0 assets, Node.js and the Python packages; the model weights come on first use
ENV UV_NO_CACHE=1 PHOTO2AVATAR_HOME=/data
RUN bash scripts/setup_colab.sh /app && rm -rf /var/lib/apt/lists/* /data
# downloads stay in the volume; photos and results are in the folder mounted at /work
ENV PATH=/app/.venv/bin:/root/.local/bin:$PATH
VOLUME /data
WORKDIR /work
EXPOSE 8765
ENTRYPOINT ["photo2avatar"]
CMD ["--help"]
