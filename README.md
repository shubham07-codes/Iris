# Iris

Based on the original [eyePhone project](https://github.com/kr812345/eyePhone).

**Open-source, Android-first real-time visual and spatial-audio companion for blind and low-vision Orientation & Mobility (O&M).**

- **Landing Page & 3D Eye Demo:** [https://kr812345.github.io/eyePhone/](https://kr812345.github.io/eyePhone/)
- **Latest Alpha APK (`v0.1.2-alpha`, 10.7 MB ARM, Release-Signed):** [Direct APK](https://kr812345.github.io/eyePhone/downloads/eyePhone-v0.1.2-alpha.apk) · [ZIP Mirror (5.6 MB)](https://kr812345.github.io/eyePhone/downloads/eyePhone-v0.1.2-alpha-apk.zip) · [GitHub Release](https://github.com/kr812345/eyePhone/releases/tag/v0.1.2-alpha)

> [!CAUTION]
> **Physical Safety Notice:** Iris is an experimental **Orientation & Mobility (O&M) companion** designed to be used **alongside** a white cane, guide dog, and formal O&M training—**never** as a standalone primary navigation tool or medical device. Computer vision and depth estimation have blind spots (clean glass, drop-offs, sunlight glare, poor lighting, network loss).

---

## What is Iris?

Most existing assistive vision apps fall into disconnected buckets: OCR/document readers (*Seeing AI*, *Google Lookout*), slow photo-based cloud Q&A (*Be My Eyes*), or hardware-locked scanners (*Apple Magnifier* on LiDAR iPhones).

**Iris** unifies two capabilities in one open-source Android app designed around **open-ear / bone-conduction headphones** and **worst-case CPU-only phones**:

1. **Fast Reflex (Brain 1 — 100% On-Device, Offline, Millisecond Alerts):** Continuously detects obstacles, estimates distance and bearing, and sends directional **3D stereo earcons + haptics** before a collision happens—especially targeting head-height hazards (branches, low signs, open tailgates) that ground canes miss.
2. **Slow Cortex (Brain 2 — On-Demand Conversational AI, Milestone 3):** When the user taps or asks (*"What's across the street?"*, *"Read that sign"*, *"Find the café door"*), streams low-FPS video + voice to **Gemini Live API** while injecting Brain 1's real metric distance readings into the AI's context.

---

## What We Are Building

```mermaid
flowchart LR
    Cam["Camera + IMU"] --> B1["Brain 1: On-Device Reflex (<60ms CPU / <30ms GPU)"]
    Cam -- "On-Demand (1 FPS)" --> B2["Brain 2: Gemini Live Cortex (<1s)"]
    B1 --> Det["YOLO11n INT8 (LiteRT XNNPACK -> GPU/NPU)"]
    Det --> Dep["Depth Tier: ARCore -> ML Depth -> Pinhole+IMU"]
    Dep --> Trk["core-tracker: IoU + TTC + Severity + Cooldowns"]
    Trk --> Aud["3D Stereo Earcons + Haptics + Critical 2-Word TTS"]
    Trk -. "Exact Distance Context" .-> B2
    B2 --> Voice["Natural Conversational Audio (Barge-In)"]
```

### Progressive Hardware Tiers (Designed for Worst-Case CPU First)

| Component | Baseline (CPU-Only Android) | Mid-Range (GPU Delegate) | Flagship (NPU + ARCore) |
| :--- | :--- | :--- | :--- |
| **Object Detection** | `YOLO11n` INT8 `320×320` (LiteRT XNNPACK) | `YOLO11n` INT8 `320/640` (GPU) | `YOLO11n` `640×640` (NPU) |
| **Distance Estimation** | Calibrated Pinhole + IMU Pitch (`<0.1 ms`) | Monocular ML Depth | ARCore Depth API |
| **Target Reflex Rate** | `12 FPS` walking / `4 FPS` still | `24 FPS` walking / `5 FPS` still | `30 FPS` walking / `5 FPS` still |

---

## Active Blockers

Full details and workarounds are tracked in [`docs/blockers.md`](docs/blockers.md).

| ID | Blocker | Severity | Mitigation |
| :--- | :--- | :--- | :--- |
| **B1** | Dev host has **5.8 GB RAM, 4 cores, no NVIDIA GPU** | **High** | Capped Gradle heap (`-Xmx2048m`), no emulators, CI APK builds, Colab/Kaggle ML scripts. |
| **B2** | JDK 17 & Android SDK missing from shell `PATH` | **Low** | **Resolved:** Configured via `JAVA_HOME=/home/krishna/.local/jdk/current` & `android/local.properties`. |
| **B3** | GitHub CLI (`gh`) login required to push new remote | **Medium** | **Resolved:** Public repo live at [`kr812345/eyePhone`](https://github.com/kr812345/eyePhone). |
| **B4** | Physical Android phone model unconfirmed for field tests | **High** | Built for worst-case CPU-only baseline; awaiting real `adb` device validation. |
| **B5** | COCO-80 model lacks stairs, curbs, potholes, glass, branches | **High** | Milestone 1 proves pipeline on COCO; Milestone 2 fine-tunes `YOLO11n-Hazard`. |
| **B6** | Gemini Live API key & billing needed for Brain 2 | **Medium** | Deferred to Milestone 3; Brain 1 is 100% free & offline. |
| **B7** | Validation with blind / low-vision testers & O&M specialists | **High** | Required before any v1 release outside experimental testing. |

---

## Technical Problems We Face & How We Solve Them

| Technical Problem | Root Cause | Iris Solution |
| :--- | :--- | :--- |
| **Cloud latency & offline blackouts** | 4G/5G upload + inference takes 300–1,500+ ms and fails in subways/elevators. | Two-Brain split: Brain 1 runs **100% locally**; cloud AI is strictly on-demand. |
| **TTS speech is too slow for collision alerts** | Speaking *"Chair 1.2 meters left"* takes ~1.8 s (~2.5 m walked). | **Stereo-panned acoustic earcons** (pitch/tempo = distance) + **haptics** (`<50 ms`). |
| **Earphones blocking street traffic sounds** | In-ear / ANC buds mask approaching cars and echolocation cues. | Designed for **open-ear / bone-conduction headphones** + transient `AudioFocus` ducking. |
| **Clean glass & direct sunlight blind depth** | IR/LiDAR passes through glass; harsh sun washes out IR depth. | Fine-tune YOLO on `glass_door_frame` / `door_handle`; fallback gracefully to RGB/pinhole depth. |
| **Thermal throttling & battery drain** | Continuous 30 FPS camera + ML heats phones in 15–20 minutes. | **IMU adaptive FPS** (4 FPS idle -> 12–30 FPS walking) + `PowerManager` thermal throttling. |
| **GC stutters in the camera hot loop** | Allocating bitmaps/arrays per frame causes jitter on budget phones. | Reusable `ByteBuffer` ring pool + zero-allocation `core-tracker` & `core-audio` hot loops. |
| **Chest-lanyard / tilted phone angles** | Hands-free neck pouches tilt downward/upward while walking. | IMU gravity vector normalizes pitch so ground vs. head-height hazards stay accurate. |

---

## What We Solved (Living Log)

| Milestone | Key Engineering Solutions Landed |
| :--- | :--- |
| **M0 — Foundation** | Established Apache-2.0 licensing & safety boundary (`DEC-007`), multi-agent contract (`AGENTS.md`), 8 crisp architecture Decision Memos (`docs/decisions/`), hardware-verified blocker log (`docs/blockers.md`), and GitHub Actions CI. |
| **M1 — Fast Reflex** | Implemented Android multi-module Fast Reflex pipeline (`:core-tracker`, `:core-telemetry`, `:core-camera`, `:core-perception`, `:core-audio`, `:app`): zero-Android pure-Kotlin IoU/TTC tracker & thermal/FPS governor (12 passing unit tests), CameraX `STRATEGY_KEEP_ONLY_LATEST` + pooled RGB buffers, CPU-first `YOLO11n` INT8 LiteRT detector with safe GPU fallback & model-missing guard, `<0.1 ms` pinhole+IMU depth baseline, 3D stereo earcon & haptic feedback, TalkBack-first Compose UI, `ml/export_yolo11n.py`, and release-signed (`v2+v3` cert) compact ARM APK (`10.7 MB`, down from `34.7 MB`) served same-origin with a `5.6 MB` ZIP mirror on GitHub Pages. |
| **Focused guidance trial** | WVAB-inspired focus retention, directional speech cooldowns, portrait frame rotation and five recent objects. Tested on the JVM and launched on Realme RMX3085. Live accuracy and latency remain unverified. |
| **Relative depth trial** | [Prepare MiDaS](ml/README.md) for a separate offline heatmap and three relative readings. 128×128 map with a low-texture guard. Two camera-free tests passed on Realme RMX3085. No metric ranging, wall classification or depth-triggered warnings. |
| **Scene features trial** | [Prepare DeepLab](ml/README.md) for offline walls, stairs, doors and 11 other feature groups. Display-only. On the Realme, the median interval between synthetic scans with depth running fell from 1217 ms to 323 ms. |

---

## Architecture & Multi-Agent Documentation

Every coding agent or contributor should read these in order:

- [`AGENTS.md`](AGENTS.md) — Module boundaries, latency/memory budgets, build commands, and PR rules.
- [`docs/architecture.md`](docs/architecture.md) — Two-Brain dataflow, threading model, buffer pooling, and hardware tiers.
- [`docs/decisions/README.md`](docs/decisions/README.md) — Crisp 15–25 line Decision Memos explaining every choice and rejected alternative.
- [`docs/blockers.md`](docs/blockers.md) — Active blockers and verified mitigations.
- [`CONTRIBUTING.md`](CONTRIBUTING.md) & [`SECURITY.md`](SECURITY.md) — Contribution checklist and physical-safety reporting.

---

## Roadmap

- [x] **Milestone 0:** Open-source foundation, `AGENTS.md`, crisp Decision Memos (`DEC-001`–`DEC-008`), blockers & architecture docs, CI workflow.
- [x] **Milestone 1 (`v0.1`):** Android multi-module Fast Reflex pipeline (CameraX + LiteRT `YOLO11n` XNNPACK/GPU + Pinhole/IMU depth + 3D spatial earcons + TalkBack-first UI + unit tests + debug APK).
- [ ] **Milestone 2 (`v0.5`):** Fine-tuned `YOLO11n-Hazard` (stairs, curbs, potholes, glass doors, overhanging branches) + ARCore/ML depth + 30-min thermal/battery walk hardening.
- [ ] **Milestone 3 (`v1.0-rc`):** Brain 2 on-demand Gemini Live API conversational voice+vision with Brain 1 distance telemetry injection.
- [ ] **Milestone 4 (`v1.0`):** Tested v1 APK release on GitHub Releases + WCAG AAA open-source landing page.

---

## Quick Start (Build & Test)

```bash
# 1. Optional: export CPU-first 320x320 INT8 YOLO11n model (run on Python / Colab)
pip install ultralytics tensorflow
python ml/export_yolo11n.py --imgsz 320

# 2. Run all unit tests + build debug APK
cd android
export JAVA_HOME=/home/krishna/.local/jdk/current
export ANDROID_HOME=/home/krishna/Android/Sdk
./gradlew :core-tracker:test :core-telemetry:test :app:testDebugUnitTest :app:assembleDebug
```

The debug APK outputs to `android/app/build/outputs/apk/debug/app-debug.apk`.

## License

Licensed under the [Apache License, Version 2.0](LICENSE).
