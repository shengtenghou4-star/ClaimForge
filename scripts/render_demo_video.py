from __future__ import annotations

import argparse
import ast
import shutil
import subprocess
import tempfile
import wave
from dataclasses import dataclass
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

WIDTH = 1280
HEIGHT = 720
FPS = 24
SPEECH_RATE = 142
SPEED_UP = 1.445
TAIL_SECONDS = 1.2

BG = "#08111f"
PANEL = "#101d31"
PANEL_2 = "#13243c"
LINE = "#273a55"
TEXT = "#eef5ff"
MUTED = "#9fb1c8"
CYAN = "#59d9ff"
GREEN = "#59e3a7"
AMBER = "#ffca69"
RED = "#ff7b8f"


@dataclass(frozen=True)
class Scene:
    key: str
    kicker: str
    title: str
    narration: str
    bullets: tuple[str, str, str]
    kind: str


SCENES = (
    Scene(
        "01",
        "THE PROBLEM",
        "A fraud score is not a product.",
        "Most machine learning projects stop at a probability. An insurance team cannot. Investigators have limited capacity, claims have different financial exposure, evidence must be preserved, and every decision must survive review. ClaimForge starts where the classifier usually ends: it turns risk into an auditable operating decision.",
        ("Limited investigators", "Unequal claim value", "Evidence and accountability"),
        "problem",
    ),
    Scene(
        "02",
        "THE OPERATING LOOP",
        "From claim intake to governed learning.",
        "A claim enters through a data quality gate. Transparent rules and a machine learning challenger produce a hybrid risk score. ClaimForge converts that score into expected recovery, subtracts review cost, and builds a capacity constrained queue. Investigators then assign, document, adjudicate, and close cases. Only conservative outcomes return to the learning loop.",
        ("Intake to score to value", "Queue to investigate to adjudicate", "Audit to conservative feedback"),
        "flow",
    ),
    Scene(
        "03",
        "COMMAND CENTER",
        "One portfolio. One daily decision surface.",
        "The command center summarizes twelve thousand seeded claims. It shows out of time discrimination, queue size, expected leakage, and the distribution around the review threshold. The point is not another dashboard. The point is to make the daily tradeoff visible: how much risk exists, where it sits, and what the team can act on today.",
        ("12,000 seeded claims", "Out-of-time AUC: 0.762", "Actionable threshold and exposure"),
        "command",
    ),
    Scene(
        "04",
        "INVESTIGATION ECONOMICS",
        "Prioritize value, not just probability.",
        "Two claims with the same fraud probability can have very different business value. ClaimForge ranks expected recovery after investigation cost. At a capacity of two hundred reviews, the seeded out of time run produced about five hundred and three thousand dollars of realized value and captured sixty seven point nine percent of fraudulent claim amount. Capacity, cost, and recovery assumptions remain explicit.",
        ("Value at 200 reviews: $503K", "Fraud amount captured: 67.9%", "Capacity and cost remain adjustable"),
        "queue",
    ),
    Scene(
        "05",
        "CLAIM TRIAGE",
        "Explain why a claim deserves attention.",
        "A reviewer can inspect the facts behind a referral: reporting delay, prior claims, repair distance, corroboration, severity, and coverage usage. The public browser demo uses a transparent scenario simulator and labels it honestly. The full Python product uses the trained model, reason codes, and a versioned threshold. Human review stays in the loop.",
        ("Risk score plus reason codes", "Transparent public simulator", "No automatic denial or accusation"),
        "score",
    ),
    Scene(
        "06",
        "CASE OPERATIONS",
        "Freeze the evidence. Track the work.",
        "Selected claims become persistent cases with ownership, priority, due dates, notes, and guarded workflow transitions. The evidence snapshot is hashed and append only. Conflicting writes are rejected. Audit events record before and after state, while optimistic locking prevents silent overwrites. The model recommendation becomes a traceable investigation record.",
        ("Assignment and due dates", "Append-only evidence and notes", "Version-guarded transitions"),
        "case",
    ),
    Scene(
        "07",
        "INDEPENDENT AUDIT",
        "The system has its own adversarial gate.",
        "Ordinary tests ask whether the product behaves as designed. The independent audit agent asks whether the design can be abused. It attacks fail open authentication, actor spoofing, evidence tampering, ambiguous feedback labels, SQL injection, dependency vulnerabilities, and model artifact integrity. Critical or high findings block release. The current mandatory controls pass six out of six.",
        ("6 of 6 runtime controls", "0 blocking findings", "Security lane is separate from CI"),
        "audit",
    ),
    Scene(
        "08",
        "EVIDENCE, NOT HYPE",
        "Strong proof with an explicit boundary.",
        "The repository demonstrates architecture, engineering, economics, governance, and delivery. It does not claim carrier grade fraud lift from synthetic outcomes. Real labels are delayed and selectively investigated, and production use requires privacy, legal, actuarial, claims, and model risk review. That limitation is part of the product, not hidden in fine print.",
        ("Synthetic proof is not carrier performance", "Real labels are policy-biased", "Production review remains mandatory"),
        "limits",
    ),
    Scene(
        "09",
        "CLAIMFORGE",
        "A model that can enter an organization.",
        "ClaimForge is an audited insurance claims decision intelligence system: model, economics, workflow, evidence, feedback, deployment, and independent controls in one reproducible repository. Open the live demo, inspect the code, or run the five minute proof. The core idea is simple: a useful model must create value, fit human operations, and remain accountable after deployment.",
        ("Live interactive demo", "Reproducible five-minute proof", "Built for insurance and applied ML roles"),
        "close",
    ),
)


def require_command(name: str) -> str:
    path = shutil.which(name)
    if not path:
        raise SystemExit(f"Required command not found: {name}")
    return path


def pick_font(*paths: str) -> str:
    for path in paths:
        if Path(path).exists():
            return path
    raise SystemExit("No supported font found")


FONT_REGULAR = pick_font(
    "/usr/share/fonts/opentype/inter/InterDisplay-Regular.otf",
    "/usr/share/fonts/truetype/inter/Inter-Regular.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
)
FONT_BOLD = pick_font(
    "/usr/share/fonts/opentype/inter/InterDisplay-Bold.otf",
    "/usr/share/fonts/truetype/inter/Inter-Bold.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
)


def font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(FONT_BOLD if bold else FONT_REGULAR, size)


F12 = font(12)
F14 = font(14)
F16 = font(16)
F18 = font(18)
F20 = font(20, True)
F28 = font(28, True)
F32 = font(32, True)
F40 = font(40, True)
F52 = font(52, True)
F64 = font(64, True)


def rounded(draw: ImageDraw.ImageDraw, box: tuple[int, int, int, int], radius: int = 20, fill: str = PANEL) -> None:
    draw.rounded_rectangle(box, radius=radius, fill=fill, outline=LINE, width=1)


def write(draw: ImageDraw.ImageDraw, xy: tuple[float, float], value: str, selected_font: ImageFont.FreeTypeFont, fill: str = TEXT, anchor: str | None = None) -> None:
    draw.text(xy, value, font=selected_font, fill=fill, anchor=anchor)


def wrapped_lines(draw: ImageDraw.ImageDraw, value: str, selected_font: ImageFont.FreeTypeFont, max_width: int) -> list[str]:
    lines: list[str] = []
    current = ""
    for word in value.split():
        candidate = f"{current} {word}".strip()
        if draw.textlength(candidate, font=selected_font) <= max_width:
            current = candidate
        else:
            if current:
                lines.append(current)
            current = word
    if current:
        lines.append(current)
    return lines


def draw_shell(draw: ImageDraw.ImageDraw, scene: Scene, index: int) -> int:
    draw.ellipse((-250, -250, 500, 500), fill="#0d2944")
    draw.ellipse((1050, -160, 1500, 290), fill="#101f43")
    draw.rounded_rectangle((52, 40, 96, 84), 14, fill=CYAN)
    write(draw, (74, 62), "CF", F16, BG, "mm")
    write(draw, (112, 52), "ClaimForge", F20)
    write(draw, (112, 76), "Public product tour", F12, MUTED)
    write(draw, (1226, 60), f"{index:02d} / {len(SCENES):02d}", F14, MUTED, "rm")
    write(draw, (52, 122), scene.kicker, F14, CYAN)
    y = 150
    for line in wrapped_lines(draw, scene.title, F52, 700):
        write(draw, (52, y), line, F52)
        y += 58
    draw.line((52, 665, 1228, 665), fill=LINE, width=1)
    write(draw, (52, 686), "Seeded synthetic evidence · no production carrier performance claimed", F12, MUTED)
    write(draw, (1228, 686), "github.com/shengtenghou4-star/7", F12, CYAN, "ra")
    return y


def draw_bullets(draw: ImageDraw.ImageDraw, bullets: tuple[str, str, str], y: int) -> None:
    for index, bullet in enumerate(bullets):
        top = y + index * 62
        rounded(draw, (52, top, 663, top + 50), 14, PANEL_2)
        draw.ellipse((67, top + 16, 83, top + 32), fill=GREEN)
        write(draw, (95, top + 25), bullet, F16, anchor="lm")


def draw_problem(draw: ImageDraw.ImageDraw) -> None:
    rounded(draw, (800, 120, 1228, 620), 24)
    write(draw, (830, 155), "MODEL OUTPUT", F14, MUTED)
    write(draw, (1014, 260), "0.82", F64, CYAN, "mm")
    write(draw, (1014, 316), "fraud probability", F16, MUTED, "mm")
    draw.line((850, 365, 1178, 365), fill=LINE)
    write(draw, (1014, 410), "Now what?", F32, AMBER, "mm")
    for y, question in zip((465, 503, 541), ("Who reviews it?", "What is it worth?", "Can we prove the decision?"), strict=True):
        write(draw, (1014, y), f"• {question}", F16, anchor="mm")


def draw_flow(draw: ImageDraw.ImageDraw) -> None:
    nodes = ("Intake", "Score", "Value", "Queue", "Investigate", "Audit", "Learn")
    for index, label in enumerate(nodes):
        x = 52 + index * 167
        rounded(draw, (x, 430, x + 155, 514), 16, PANEL_2)
        write(draw, (x + 77, 472), label, F16, anchor="mm")
        if index < len(nodes) - 1:
            write(draw, (x + 161, 472), "→", F20, CYAN, "mm")


def draw_command(draw: ImageDraw.ImageDraw) -> None:
    rounded(draw, (825, 122, 1228, 620), 24)
    write(draw, (855, 154), "PORTFOLIO COMMAND CENTER", F14, CYAN)
    kpis = (("CLAIMS", "12,000"), ("OOT AUC", "0.762"), ("QUEUE VALUE", "$503K"), ("CAPTURE", "67.9%"))
    for index, (label, value) in enumerate(kpis):
        x = 855 + (index % 2) * 175
        y = 185 + (index // 2) * 100
        rounded(draw, (x, y, x + 155, y + 82), 14, PANEL_2)
        write(draw, (x + 14, y + 18), label, F12, MUTED)
        write(draw, (x + 14, y + 44), value, F28)
    write(draw, (855, 405), "RISK DISTRIBUTION", F12, MUTED)
    for index, value in enumerate((8, 14, 25, 44, 68, 92, 100, 86, 66, 45, 30, 20, 13, 9, 6)):
        x = 855 + index * 22
        height = value * 1.25
        draw.rounded_rectangle((x, 555 - height, x + 14, 555), 4, fill=CYAN)
    draw.line((855, 500, 1190, 500), fill=AMBER, width=2)
    write(draw, (1190, 492), "review threshold", F12, AMBER, "ra")


def draw_queue(draw: ImageDraw.ImageDraw) -> None:
    rounded(draw, (745, 120, 1228, 620), 24)
    write(draw, (775, 151), "INVESTIGATION QUEUE", F14, CYAN)
    rows = (("1", "CF-10482", "91%", "$19,155"), ("2", "CF-11807", "87%", "$15,035"), ("3", "CF-10914", "82%", "$25,695"), ("4", "CF-10163", "79%", "$10,675"), ("5", "CF-11742", "74%", "$18,235"))
    y = 185
    for rank, claim_id, risk, value in rows:
        rounded(draw, (775, y, 1198, y + 64), 12, PANEL_2)
        draw.rounded_rectangle((790, y + 14, 826, y + 50), 10, fill="#1f3b60")
        write(draw, (808, y + 32), rank, F16, CYAN, "mm")
        write(draw, (842, y + 21), claim_id, F16)
        write(draw, (842, y + 45), "reason-coded human review", F12, MUTED)
        write(draw, (1085, y + 21), risk, F18, RED, "ra")
        write(draw, (1182, y + 45), value, F14, GREEN, "ra")
        y += 75
    rounded(draw, (775, 570, 1198, 604), 10, "#0b1728")
    write(draw, (790, 587), "Capacity 200", F12, MUTED, "lm")
    write(draw, (1182, 587), "Expected net value $503K", F14, GREEN, "rm")


def draw_score(draw: ImageDraw.ImageDraw) -> None:
    rounded(draw, (790, 120, 1228, 620), 24)
    write(draw, (820, 150), "CLAIM SCENARIO", F14, CYAN)
    center_x, center_y, radius = 1009, 305, 103
    draw.ellipse((center_x - radius, center_y - radius, center_x + radius, center_y + radius), fill="#20324a")
    draw.pieslice((center_x - radius, center_y - radius, center_x + radius, center_y + radius), -90, 143, fill=RED)
    draw.ellipse((center_x - 72, center_y - 72, center_x + 72, center_y + 72), fill=PANEL)
    write(draw, (center_x, center_y - 8), "64%", F40, anchor="mm")
    write(draw, (center_x, center_y + 34), "PRIORITIZE", F14, RED, "mm")
    for y, reason in zip((445, 495, 545), ("Late reporting", "No police report", "Remote repair shop"), strict=True):
        rounded(draw, (820, y, 1198, y + 42), 10, PANEL_2)
        draw.ellipse((836, y + 15, 848, y + 27), fill=AMBER)
        write(draw, (860, y + 21), reason, F14, anchor="lm")


def draw_case(draw: ImageDraw.ImageDraw) -> None:
    rounded(draw, (750, 120, 1228, 620), 24)
    write(draw, (780, 150), "CASE CF-10482", F14, CYAN)
    y = 185
    for label, value in (("Owner", "investigator-alice"), ("Priority", "critical"), ("Due", "2026-07-20"), ("Version", "4")):
        write(draw, (780, y), label.upper(), F12, MUTED)
        write(draw, (920, y), value, F16)
        y += 45
    draw.line((780, 365, 1198, 365), fill=LINE)
    write(draw, (780, 393), "APPEND-ONLY TIMELINE", F12, MUTED)
    for y, (time, event) in zip((425, 467, 509, 551), (("09:11", "Case created"), ("09:24", "Assigned and triaged"), ("10:03", "Repair invoice requested"), ("11:40", "Evidence hash verified")), strict=True):
        draw.ellipse((785, y + 4, 797, y + 16), fill=GREEN)
        write(draw, (810, y), time, F12, MUTED)
        write(draw, (865, y), event, F14)


def draw_audit(draw: ImageDraw.ImageDraw) -> None:
    rounded(draw, (720, 120, 1228, 620), 24)
    write(draw, (750, 150), "INDEPENDENT AUDIT AGENT", F14, CYAN)
    controls = (("AUTH-001", "Fail closed authentication"), ("AUTH-002", "Trusted actor identity"), ("EVID-001", "Tamper-resistant evidence"), ("LABEL-001", "Conservative feedback labels"), ("SQL-001", "Injection resistance"), ("CI-001", "Independent release gate"))
    y = 185
    for code, label in controls:
        rounded(draw, (750, y, 1198, y + 54), 11, PANEL_2)
        write(draw, (770, y + 27), code, F14, CYAN, "lm")
        write(draw, (890, y + 27), label, F14, anchor="lm")
        write(draw, (1178, y + 27), "PASS", F14, GREEN, "rm")
        y += 64


def draw_limits(draw: ImageDraw.ImageDraw) -> None:
    rounded(draw, (755, 120, 1228, 620), 24)
    write(draw, (785, 155), "EVIDENCE BOUNDARY", F14, CYAN)
    rows = (("Proven", "Architecture and workflow", GREEN), ("Proven", "Reproducible seeded economics", GREEN), ("Proven", "Security and governance controls", GREEN), ("Not claimed", "Carrier fraud lift", AMBER), ("Not claimed", "Enterprise IAM and scale", AMBER), ("Required", "Real-data model-risk review", RED))
    y = 190
    for status, label, colour in rows:
        rounded(draw, (785, y, 1198, y + 56), 12, PANEL_2)
        write(draw, (805, y + 28), status.upper(), F12, colour, "lm")
        write(draw, (930, y + 28), label, F14, anchor="lm")
        y += 66


def draw_close(draw: ImageDraw.ImageDraw) -> None:
    rounded(draw, (770, 135, 1228, 590), 28)
    draw.rounded_rectangle((920, 185, 1078, 343), 45, fill=CYAN)
    write(draw, (999, 264), "CF", F64, BG, "mm")
    write(draw, (999, 392), "CLAIMFORGE", F32, anchor="mm")
    write(draw, (999, 435), "Model · Economics · Operations · Audit", F14, MUTED, "mm")
    draw.rounded_rectangle((850, 485, 1148, 535), 15, fill="#162c48", outline=CYAN)
    write(draw, (999, 510), "OPEN THE LIVE DEMO →", F16, CYAN, "mm")


def render_slide(scene: Scene, index: int, output: Path) -> None:
    image = Image.new("RGB", (WIDTH, HEIGHT), BG)
    draw = ImageDraw.Draw(image)
    title_bottom = draw_shell(draw, scene, index)
    if scene.kind != "flow":
        draw_bullets(draw, scene.bullets, max(390, title_bottom + 25))
    {
        "problem": draw_problem,
        "flow": draw_flow,
        "command": draw_command,
        "queue": draw_queue,
        "score": draw_score,
        "case": draw_case,
        "audit": draw_audit,
        "limits": draw_limits,
        "close": draw_close,
    }[scene.kind](draw)
    image.save(output, optimize=True)


def wav_duration(path: Path) -> float:
    with wave.open(str(path), "rb") as audio:
        return audio.getnframes() / audio.getframerate()


def timestamp(seconds: float) -> str:
    milliseconds = round(seconds * 1000)
    hours, milliseconds = divmod(milliseconds, 3_600_000)
    minutes, milliseconds = divmod(milliseconds, 60_000)
    whole_seconds, milliseconds = divmod(milliseconds, 1000)
    return f"{hours:02d}:{minutes:02d}:{whole_seconds:02d}.{milliseconds:03d}"


def run(command: list[str]) -> None:
    subprocess.run(command, check=True)


def build_video(output_dir: Path) -> dict[str, Path | float]:
    ffmpeg = require_command("ffmpeg")
    require_command("ffprobe")
    espeak = require_command("espeak")
    output_dir.mkdir(parents=True, exist_ok=True)
    video_path = output_dir / "claimforge-demo.mp4"
    subtitle_path = output_dir / "claimforge-demo.vtt"
    poster_path = output_dir / "claimforge-demo-poster.png"

    with tempfile.TemporaryDirectory(prefix="claimforge-video-") as temporary:
        workspace = Path(temporary)
        clips: list[Path] = []
        captions = ["WEBVTT", ""]
        cursor = 0.0

        for index, scene in enumerate(SCENES, 1):
            slide = workspace / f"{scene.key}.png"
            narration = workspace / f"{scene.key}.wav"
            clip = workspace / f"{scene.key}.mp4"
            render_slide(scene, index, slide)
            run([espeak, "-v", "en-us", "-s", str(SPEECH_RATE), "-p", "42", "-a", "170", "-w", str(narration), scene.narration])
            duration = (wav_duration(narration) + TAIL_SECONDS) / SPEED_UP
            run([
                ffmpeg,
                "-y",
                "-loglevel",
                "error",
                "-loop",
                "1",
                "-framerate",
                str(FPS),
                "-i",
                str(slide),
                "-i",
                str(narration),
                "-filter_complex",
                f"[1:a]atempo={SPEED_UP},apad=pad_dur={TAIL_SECONDS / SPEED_UP:.6f}[a]",
                "-map",
                "0:v",
                "-map",
                "[a]",
                "-t",
                f"{duration:.6f}",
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
                str(FPS),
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
            ])
            clips.append(clip)
            captions.extend((str(index), f"{timestamp(cursor)} --> {timestamp(cursor + duration)}", scene.narration, ""))
            cursor += duration
            if index == 1:
                shutil.copyfile(slide, poster_path)

        concat_file = workspace / "concat.txt"
        concat_file.write_text("".join(f"file '{path}'\n" for path in clips), encoding="utf-8")
        run([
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
            "comment=Seeded synthetic evidence; no production carrier performance claimed",
            "-movflags",
            "+faststart",
            str(video_path),
        ])
        subtitle_path.write_text("\n".join(captions), encoding="utf-8")

    return {"video": video_path, "subtitles": subtitle_path, "poster": poster_path, "duration": cursor}


def main() -> None:
    parser = argparse.ArgumentParser(description="Render the reproducible ClaimForge three-minute product tour.")
    parser.add_argument("--output-dir", type=Path, default=Path("site/media"))
    arguments = parser.parse_args()
    result = build_video(arguments.output_dir)
    print(f"video={result['video']}")
    print(f"subtitles={result['subtitles']}")
    print(f"poster={result['poster']}")
    print(f"duration_seconds={result['duration']:.3f}")


if __name__ == "__main__":
    main()
