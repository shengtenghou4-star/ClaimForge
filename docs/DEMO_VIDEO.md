# Three-Minute Product Tour

The public video is served at:

- `https://shengtenghou4-star.github.io/7/video.html`
- `https://shengtenghou4-star.github.io/7/media/claimforge-demo.mp4`

It is generated from repository code rather than maintained as an opaque binary. The Pages workflow installs the pinned operating-system tools, renders nine 1280×720 scenes, creates English narration and WebVTT captions, validates the H.264 output, and deploys the exact checked artifact.

## Reproduce locally

Ubuntu or Debian:

```bash
sudo apt-get install espeak ffmpeg fonts-dejavu-core
python -m pip install pillow
python scripts/render_demo_video.py --output-dir site/media
```

Expected outputs:

- `site/media/claimforge-demo.mp4`
- `site/media/claimforge-demo.vtt`
- `site/media/claimforge-demo-poster.png`

The final duration must remain between 179.0 and 181.5 seconds. The build fails if the video, captions, poster, H.264 codec, or 1280×720 frame is missing.

## Story structure

1. Why a fraud probability is not an operating product.
2. The intake-to-feedback decision loop.
3. Portfolio command center.
4. Capacity-constrained investigation economics.
5. Explainable claim triage.
6. Persistent case operations and append-only evidence.
7. Independent adversarial audit controls.
8. Explicit evidence and production boundaries.
9. The complete hiring and pilot proposition.

## Honest boundary

The video presents seeded synthetic results and the audited architecture. It does not claim carrier-grade fraud lift, enterprise identity management, production-scale persistence, or completed model-risk approval. Those require approved carrier data and organizational review.
