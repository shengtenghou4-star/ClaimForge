# Three-Minute Product Tour

The public video is served at:

- `https://shengtenghou4-star.github.io/ClaimForge/video.html`
- `https://shengtenghou4-star.github.io/ClaimForge/media/claimforge-demo.mp4`

It is generated from repository code. The Pages workflow installs the required system tools, renders nine 1280×720 scenes, creates English narration and WebVTT captions, validates the H.264 output, checks evidence-boundary phrases, and deploys the exact verified artifact.

## Reproduce locally

Ubuntu or Debian:

```bash
sudo apt-get install espeak ffmpeg fonts-dejavu-core
python -m pip install pillow
python scripts/render_demo_video_scoped.py --output-dir site/media
```

Expected outputs:

- `site/media/claimforge-demo.mp4`
- `site/media/claimforge-demo.vtt`
- `site/media/claimforge-demo-poster.png`

The duration must remain between 179.0 and 181.5 seconds. The build fails if the video, captions, poster, H.264 codec, 1280×720 frame, or required scope language is missing.

## Story structure

1. Why a fraud probability is not an operating product.
2. The intake-to-feedback decision loop.
3. Portfolio command center.
4. Assumption-driven investigation economics.
5. Explainable human-review triage.
6. Persistent case operations and append-only evidence constraints.
7. Self-authored automated security controls.
8. Historical, synthetic, and production evidence boundaries.
9. A production-oriented prototype with a governed pilot path.

## Evidence boundary

The video uses generated operating results and explicit review-cost/recovery assumptions. Historical fraud evidence covers 1994–1996. The automated control lane is not a third-party audit or assurance opinion. The video does not claim current carrier fraud lift, validated ROI, fairness approval, enterprise identity, production-scale persistence, or completed model-risk approval.
