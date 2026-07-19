from __future__ import annotations

import argparse
from pathlib import Path

import render_demo_video as base

TARGET_SECONDS = 180.0

scenes = list(base.SCENES)
scenes[3] = base.Scene(
    "04",
    "ASSUMPTION-DRIVEN ECONOMICS",
    "Prioritize value, not just probability.",
    (
        "Two claims with the same fraud probability can have very different business value. "
        "ClaimForge ranks expected recovery after investigation cost. At two hundred reviews, "
        "the seeded run produced about five hundred and three thousand dollars of scenario value "
        "and captured sixty seven point nine percent of generated fraudulent amount. Capacity, "
        "cost, and recovery are explicit assumptions, not validated carrier savings."
    ),
    (
        "Scenario value at 200 reviews: $503K",
        "Generated fraud amount captured: 67.9%",
        "Cost and recovery are assumptions",
    ),
    "queue",
)
scenes[6] = base.Scene(
    "07",
    "AUTOMATED SECURITY CONTROLS",
    "A separate release-blocking control lane.",
    (
        "Ordinary tests ask whether the product behaves as designed. A separate self-authored "
        "control lane attacks fail open authentication, actor spoofing, evidence tampering, "
        "ambiguous feedback labels, SQL injection, dependency vulnerabilities, and model artifact "
        "integrity. Critical or high failures block release. Six mandatory controls currently pass. "
        "This automation is not a third party audit or assurance opinion."
    ),
    (
        "6 of 6 runtime controls",
        "0 blocking findings",
        "Self-authored automation, not external assurance",
    ),
    "audit",
)
scenes[7] = base.Scene(
    "08",
    "EVIDENCE, NOT HYPE",
    "Strong proof with an explicit boundary.",
    (
        "The repository demonstrates architecture, engineering, governance, and assumption-driven "
        "economics. Historical public claims show ranking signal from nineteen ninety four through "
        "nineteen ninety six, not modern carrier transfer. Real labels are delayed and selectively "
        "investigated. Production use still requires privacy, legal, actuarial, claims, fairness, "
        "security, and model risk review."
    ),
    (
        "Historical evidence is not modern transfer",
        "Synthetic economics are assumptions",
        "Production review remains mandatory",
    ),
    "limits",
)
scenes[8] = base.Scene(
    "09",
    "CLAIMFORGE",
    "A production-oriented prototype with evidence boundaries.",
    (
        "ClaimForge is a control-tested insurance claims decision prototype: model, scenario "
        "economics, workflow, evidence, feedback, deployment, and automated controls in one "
        "reproducible repository. Open the live demo, inspect the code, or run the five minute proof. "
        "The core idea is simple: a useful model must fit human operations and remain accountable, "
        "while every public claim stays inside the evidence."
    ),
    (
        "Live interactive demo",
        "Reproducible public benchmarks",
        "Built for insurance and applied ML roles",
    ),
    "close",
)
SCOPED_SCENES = tuple(scenes)


def build_scoped_video(output_dir: Path) -> dict[str, Path | float]:
    ffmpeg = base.require_command("ffmpeg")
    base.require_command("ffprobe")
    espeak = base.require_command("espeak")
    output_dir.mkdir(parents=True, exist_ok=True)
    video_path = output_dir / "claimforge-demo.mp4"
    subtitle_path = output_dir / "claimforge-demo.vtt"
    poster_path = output_dir / "claimforge-demo-poster.png"

    with base.tempfile.TemporaryDirectory(prefix="claimforge-video-") as temporary:
        workspace = Path(temporary)
        prepared: list[tuple[int, base.Scene, Path, Path, Path]] = []
        raw_seconds = 0.0

        for index, scene in enumerate(SCOPED_SCENES, 1):
            slide = workspace / f"{scene.key}.png"
            narration = workspace / f"{scene.key}.wav"
            clip = workspace / f"{scene.key}.mp4"
            base.render_slide(scene, index, slide)
            base.run(
                [
                    espeak,
                    "-v",
                    "en-us",
                    "-s",
                    str(base.SPEECH_RATE),
                    "-p",
                    "42",
                    "-a",
                    "170",
                    "-w",
                    str(narration),
                    scene.narration,
                ]
            )
            raw_seconds += base.wav_duration(narration) + base.TAIL_SECONDS
            prepared.append((index, scene, slide, narration, clip))
            if index == 1:
                base.shutil.copyfile(slide, poster_path)

        speed_up = raw_seconds / TARGET_SECONDS
        if not 0.5 <= speed_up <= 2.0:
            raise SystemExit(f"Unsupported narration speed factor: {speed_up:.3f}")

        clips: list[Path] = []
        captions = ["WEBVTT", ""]
        cursor = 0.0
        for index, scene, slide, narration, clip in prepared:
            duration = (base.wav_duration(narration) + base.TAIL_SECONDS) / speed_up
            base.run(
                [
                    ffmpeg,
                    "-y",
                    "-loglevel",
                    "error",
                    "-loop",
                    "1",
                    "-framerate",
                    str(base.FPS),
                    "-i",
                    str(slide),
                    "-i",
                    str(narration),
                    "-filter_complex",
                    f"[1:a]atempo={speed_up:.8f},apad=pad_dur={base.TAIL_SECONDS / speed_up:.8f}[a]",
                    "-map",
                    "0:v",
                    "-map",
                    "[a]",
                    "-t",
                    f"{duration:.8f}",
                    "-c:v",
                    "libx264",
                    "-preset",
                    "veryfast",
                    "-tune",
                    "stillimage",
                    "-crf",
                    "27",
                    "-pix_fmt",
                    "yuv420p",
                    "-r",
                    str(base.FPS),
                    "-c:a",
                    "aac",
                    "-b:a",
                    "96k",
                    "-ar",
                    "44100",
                    "-ac",
                    "2",
                    "-movflags",
                    "+faststart",
                    str(clip),
                ]
            )
            clips.append(clip)
            captions.extend(
                (
                    str(index),
                    f"{base.timestamp(cursor)} --> {base.timestamp(cursor + duration)}",
                    scene.narration,
                    "",
                )
            )
            cursor += duration

        concat_file = workspace / "concat.txt"
        concat_file.write_text("".join(f"file '{path}'\n" for path in clips), encoding="utf-8")
        base.run(
            [
                ffmpeg,
                "-y",
                "-loglevel",
                "error",
                "-f",
                "concat",
                "-safe",
                "0",
                "-i",
                str(concat_file),
                "-c",
                "copy",
                "-metadata",
                "title=ClaimForge public product tour",
                "-metadata",
                "comment=Generated scenario evidence and historical public benchmarks; no production carrier performance claimed",
                "-movflags",
                "+faststart",
                str(video_path),
            ]
        )
        subtitle_path.write_text("\n".join(captions), encoding="utf-8")

    return {
        "video": video_path,
        "subtitles": subtitle_path,
        "poster": poster_path,
        "duration": cursor,
        "speed_up": speed_up,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Render the evidence-scoped ClaimForge three-minute product tour."
    )
    parser.add_argument("--output-dir", type=Path, default=Path("site/media"))
    arguments = parser.parse_args()
    result = build_scoped_video(arguments.output_dir)
    print(f"video={result['video']}")
    print(f"subtitles={result['subtitles']}")
    print(f"poster={result['poster']}")
    print(f"duration_seconds={result['duration']:.3f}")
    print(f"speed_up={result['speed_up']:.6f}")


if __name__ == "__main__":
    main()
