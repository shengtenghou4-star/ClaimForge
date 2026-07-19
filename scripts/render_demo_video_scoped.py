from __future__ import annotations

import render_demo_video as base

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
base.SCENES = tuple(scenes)


if __name__ == "__main__":
    base.main()
