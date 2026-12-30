# VisionAid – AI-Powered Smart Glasses

**VisionAid** is a pair of AI-powered smart glasses designed for visually impaired users. This release includes two modules:

1. **Tactile Path Navigation**: the camera on the glasses detects tactile paving and obstacles ahead, providing spoken navigation guidance in Vietnamese.
2. **Environment Observation** (`quan_sat.py`): the user asks questions by voice ("What's ahead?", "What's on the right?"), the computer sends the latest camera frame along with the question to an **on-device vision model** (Qwen3-VL-2B), and the phone reads the answer aloud. Images are never sent to external services.

## Author

**VisionAid is developed by Đặng Đức Anh.**

- **Tactile path navigation module:** measures both edges of the tactile path and lateral offset, "shift left/right" speech rules, on-path obstacle controller (choosing detour direction, "Back on the tactile path", remembering parked vehicles when they occlude path edges), depth-based obstacle avoidance, approaching vehicle warning with false-positive filtering, and urgent prompt prioritization.
- **Environment observation module:** Ask button in the app, on-device vision model (llama.cpp + Qwen3-VL-2B), and video testing tool (`tools/thu_quan_sat.py`).
- **Virtual ESP32 glasses** to replay recorded video like a real smart-glasses camera, contradictory prompt scanner, test suite (300+ tests), and demo videos.

> **Experimental prototype — NOT yet safe for real-world use.** Only tested on recorded Hanoi sidewalk videos (replayed as an ESP32 camera stream), not yet tested with blind users walking in the real world. Always use together with a white cane.

## Demo

**Full video (3 min 33 sec, with audio): [watch / download on Releases](https://github.com/ducanhdhtb06-hub/VisionAid/releases/tag/demo-v0.1)**

| Module 1: Tactile Path Navigation | Module 2: Environment Observation |
|---|---|
| ![Tactile path navigation](docs/anh/demo_chi_duong.gif) | ![Environment observation](docs/anh/demo_quan_sat.gif) |

| Parked vehicle blocking the path — glasses guide around it | Approaching vehicle — glasses warn to stop |
|---|---|
| ![Parked vehicle blocking path](docs/anh/chi_duong_xe_lan_vach.jpg) | ![Approaching vehicle](docs/anh/chi_duong_xe_toi.jpg) |

| Asking "What is in front of me?" | Asking "What does the blue sign say?" |
|---|---|
| ![Hallway observation](docs/anh/quan_sat_hanh_lang.jpg) | ![Blue sign observation](docs/anh/quan_sat_bien_xanh.jpg) |

All spoken prompts and overlays in the videos are real system outputs produced on smartphone-recorded footage, with no staged results.
The Module 2 GIF and screenshots above were re-rendered on Nov 11 using the on-device vision model (Qwen3-VL-2B), running each question once with unmodified outputs (including minor OCR typos on signage: `"VIÊN THỐNG"`, `"VNPPT"`). Updated Module 2 demo video (36 seconds, with question and answer subtitles): [`docs/video/demo_module2_qwen.mp4`](docs/video/demo_module2_qwen.mp4). The full video in Releases was recorded on Oct 30, when the observation module still used Gemini.

## App: Using a Smartphone as Smart Glasses

**Open the app: https://ducanhdhtb06-hub.github.io/VisionAid/**

When the glasses hardware is not available, a smartphone camera stands in for the camera on the glasses: clip the phone horizontally onto a cap brim, wear earphones, and tap "Start navigation". Video frames are streamed to the computer running AI, and voice prompts are spoken through the earphones. Once the glasses hardware is available, the app stays the same and only swaps the video source.

![VisionAid app](docs/anh/app_man_hinh.jpg)

- Install as a web app: on iPhone, tap Share → "Add to Home Screen"; on Android, open menu ⋮ → "Install app".
- **Ask the glasses:** while navigating, press and hold the right half of the screen ("Hold to ask"), ask a question ("What's ahead?", "What's on the right?"), then release. The phone transcribes speech to text on-device; the computer queries the **local vision model** (Qwen3-VL-2B) with the current camera frame, and the phone speaks the answer — **under 1 second**, and images **never leave the computer**. While holding the button, the glasses stay **silent** (so voice prompts don't leak into the microphone and corrupt recognition), including hazard warnings — only ask while standing still. Once released, "Stop." still takes priority even while an answer is being spoken.
- The app requires the **AI server running on a computer**: the server prints a QR code that the app scans to know where to send frames. Opening the URL directly without scanning the QR code shows the UI and instructions, but cannot start navigation.
- App source code: [`app/`](app/) (HTML + JavaScript, no installation required).

## Architecture

The diagrams below describe the full system. This repository contains the **two modules** along with the dependencies needed to run tests; the `app_main.py` server, `NavigationMaster`, voice input pipeline, and glasses firmware come from the base project.

**Software**

![Software architecture](docs/anh/kien_truc_phan_mem.png)

**Processing Pipeline** (green: tested on PC · orange: planned · gray: concept)

![Processing pipeline](docs/anh/quy_trinh_xu_ly.png)

**Hardware:** tested setup (glasses streaming data to PC) and planned design (Android phone, BLE, vibration motors)

| Tested Setup | Planned Design (Not Yet Built) |
|---|---|
| ![Hardware architecture](docs/anh/kien_truc_phan_cung.png) | ![Planned hardware design](docs/anh/phuong_an_phan_cung.png) |

**Module Details**

| Module 1: Tactile Path Navigation | Module 2: Environment Observation |
|---|---|
| ![Module 1](docs/anh/module1_chi_duong.png) | ![Module 2](docs/anh/module2_quan_sat.png) |

## What the Glasses Do

| Situation | Voice Prompt (spoken in Vietnamese) |
|---|---|
| Tactile path found / drifting off path | "Tactile path detected." / "Shift left" / "Shift right" |
| Parked obstacle on the path | "Motorbike blocking the right side of the path. Go left." / "Motorbike blocking the center of the path. Go left, probe with your cane." / "… Use your cane to find a way around." |
| Back on the path after detour | "Back on the tactile path." |
| Approaching vehicle | "Motorbike, on the left, approaching" → "Stop." |
| Curb, stairs, head-level obstacle | "Curb ahead", "Stairs going up ahead", "Stop. Head-level obstacle" |

Design principle: **single voice, minimal speech** — while following the tactile path, only obstacles inside the path corridor are announced (objects beside the path are ignored), distances in meters are omitted, and the system never directs the user toward the roadway or an oncoming vehicle; the 5 critical hazard types are always announced.

## Environment Observation Module

Module 2 runs a **single model** locally on the computer: [llama.cpp](https://github.com/ggml-org/llama.cpp) `llama-server` (MIT) serving **Qwen3-VL-2B-Instruct** GGUF Q4_K_M (Apache-2.0, [Qwen/Qwen3-VL-2B-Instruct-GGUF](https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct-GGUF)) on GPU via Vulkan, exposed on an OpenAI-compatible endpoint at `http://127.0.0.1:8090/v1` (`AIGLASS_MAY_NHIN_URL`). The app server (`chay.py`) starts and stops it automatically. No API keys, no per-query fees, and camera frames never leave the machine. Answers are returned as text and spoken on the phone using its built-in Vietnamese TTS voice. (Until Nov 10 this module used Gemini; Gemini was removed on Nov 11.)

| Benchmark (2026-11-10, RTX 4060 Laptop) | |
|---|---|
| Single answer latency | 0.25–0.63 s |
| End-to-end (question asked to answer received on phone) | 0.39–0.67 s |
| GPU memory | ~2.2 GB, running alongside navigation on 8 GB VRAM |
| Navigation frame time under continuous queries | 115 → 186 ms/frame, returning to normal once idle |

Smaller models tested: SmolVLM2-256M produced gibberish in Vietnamese; InternVL3-1B was coherent but verbose, missed stairs, and ran slower. The 2B model occasionally misclassifies objects (e.g., mistaking a pedestrian for a motorcyclist).

Test on images / videos without glasses hardware (requires `llama-server` running; see the app server section below):

```bash
python tools/thu_quan_sat.py video.MOV --xuat ket_qua.mp4   # detect spoken questions in video, query model, export subtitled video
python tools/thu_quan_sat.py video.MOV --giay 10 30 --hoi "Phía trước có gì?"   # or specify timestamps and question manually
```

Without `--hoi`, the tool detects speech segments in the video, transcribes them locally with PhoWhisper (simulating the glasses listening for questions), and only queries the vision model on observation questions.

The Ask button is currently available only in the smartphone app (which speaks the answer aloud). The ESP32 glasses pipeline via `app_main.py` from the base project does not have the Ask button yet because the PC does not yet run local Vietnamese TTS.

## Project Structure

```
OpenAIglasses_for_Navigation/
  dan_theo_vach.py        tactile path measurement (edges, offset, skew), left/right shift rules, 3D on-path/beside-path obstacle classification
  vat_chan_vach.py        on-path obstacle controller: detour side selection, prompts, "Back on the tactile path", occluded vehicle memory
  ne_vat_can_do_sau.py    depth-based obstacle avoidance (Depth Anything V2) + detection (D-FINE), approaching vehicles, curbs
  quan_sat.py             environment observation module: frame + question -> local vision model (Qwen3-VL-2B)
  uu_tien_cau.py          urgent prompts ("Stop", "approaching", "blocking path") interrupt currently playing speech
  workflow_blindpath.py   integrates all components into the navigation pipeline (BlindPathNavigator)
  audio_*.py, obstacle_detector_client.py, crosswalk_awareness.py   supporting modules from the base project (for running tests)
  tools/thu_quan_sat.py   test environment observation on images / videos via the live API
  tools/esp32_ao/         "virtual ESP32 glasses": replays video like a real camera (56° FOV, slow network), contradictory prompt scanner
  tests/                  test suite (pytest)
  docs/superpowers/       design specs and implementation plans by milestone
loi_do_sau/
  ket_hop_3_model.py      Module 1 core: depth + object detection + tracking + speech engine (Speaker)
  giong/, tao_giong.py    Vietnamese audio fragments (.wav) concatenated for obstacle avoidance prompts, plus generation script
  gia_lap_kinh.py         degrades phone video to simulate a cheap glasses camera (noise, blur, frame drops)
  truc_tiep/              app server: iPhone streams frames -> navigation + Ask button -> prompts + WAV back to iPhone
    chay.py               starts the server, tunnel / direct WiFi mode, QR codes, and auto-launches the local vision model
    may_chu.py            WebSocket frame receiver, navigation runner, prompt sender, Ask button handler, session logger
    hoi_dap.py            Ask button backend: HoiTrenMay (local vision model)
    chung_chi.py          local HTTPS certificate generator for direct iPhone-to-laptop WiFi connections (LAN IPs only)
    static/               web app served directly by the computer (app/ is the GitHub Pages build)
```

## Installation and Running Tests

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cd OpenAIglasses_for_Navigation
python -m pytest tests -q          # no GPU, models, or API keys required
```

| Environment Variable | Default | Description |
|---|---|---|
| `AIGLASS_DAN_VACH` | enabled | new tactile path navigation (`0` = original rules) |
| `AIGLASS_VAT_CHAN_VACH` | enabled | on-path obstacle controller (`0` = legacy behavior) |
| `AIGLASS_HFOV` | 70 | camera horizontal FOV in degrees (OV2640 glasses: 56) |
| `AIGLASS_NOI_KHOANG_CACH` | 0 | `1` = announce distances in meters |

No API keys are stored in the repository; if using the chat component from the base project, place keys in `.env` (already in `.gitignore`).

## Running the App Server (iPhone as Glasses)

```bash
# 1. Local vision model for the Ask button (one-time setup; ~1.6 GB). If omitted, Ask is disabled while navigation still works.
mkdir -p ~/.local/opt ~/.local/share/glassai/qwen3vl
#    llama.cpp Vulkan build for Linux: https://github.com/ggml-org/llama.cpp/releases (llama-bXXXX-bin-ubuntu-vulkan-x64)
#    -> extract to ~/.local/opt/ ; set AIGLASS_LLAMA_SERVER if using a different path than the default in chay.py
#    Qwen3VL-2B-Instruct-Q4_K_M.gguf + mmproj-Qwen3VL-2B-Instruct-Q8_0.gguf from Qwen/Qwen3-VL-2B-Instruct-GGUF
#    -> ~/.local/share/glassai/qwen3vl/ (or AIGLASS_QWEN_VL_DIR)
# 2. Start the server (from the repository root). With iPhone and PC on the same WiFi (direct LAN, no Internet needed):
python -m loi_do_sau.truc_tiep.chay --noi-thang --trang-may-tinh
#    First time: scan the QR code to install the certificate on iPhone (Settings -> General -> About -> Certificate Trust
#    Settings -> enable), then scan the QR code to open the app. Not on the same WiFi: omit --noi-thang (uses a Cloudflare
#    tunnel, slightly higher latency).
#    Linux with ufw firewall: allow ports 8765-8766 on the local network.
```

| Variable / Flag | Description |
|---|---|
| `AIGLASS_MAY_NHIN=0` | disable auto-launching the local vision model |
| `AIGLASS_MAY_NHIN_GPU` | GPU selector for `llama-server` (defaults to NVIDIA GPU; integrated GPUs share system RAM and may run out of memory) |

Run server tests: `python -m pytest loi_do_sau/truc_tiep -q` (tests requiring sample videos, audio clips, or base-project files are automatically skipped when missing).

## Known Limitations

- While holding the Ask button, hazard warnings are muted so the microphone can clearly capture the question: only ask while standing still.
- The local 2B vision model has limited visual detail and can make mistakes; answers are for reference only and do not replace a white cane.
- Answers are spoken using the phone's built-in Vietnamese TTS voice (on iOS, turn off the silent switch to hear audio).
- Approaching-vehicle estimation relies solely on monocular depth: turning the head rapidly can trigger false approaching-vehicle alerts from parked vehicles nearby. An IMU sensor on the glasses is needed to compensate for head motion.
- Occasional object misclassifications occur (e.g., motorbike called "car"), though the detour direction remains correct.
- Roadway / sidewalk segmentation can occasionally misclassify when the user is on the sidewalk but not standing on the tactile path.
