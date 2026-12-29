<p align="center">
  <img alt="ShotoPhopEX" src="docs/images/sp-logo.png" width="120" height="120">
</p>

<h1 align="center">ShotoPhopEX</h1>

<p align="center">
  <b>The layered image editor with a generative AI studio inside it.</b><br>
  Fill, Expand, Remove, Edit, Split into Layers and text-to-image, on open-weight models,<br>
  running on your own NVIDIA GPU or Apple Silicon Mac. Written in Rust. No cloud, no account, no credits, no Python, no ComfyUI.
</p>

<p align="center">
  <img alt="Rust and CUDA" src="https://img.shields.io/badge/Rust-%2B%20CUDA%20kernels-b7410e?style=flat-square&logo=rust">
  <img alt="Runs locally on NVIDIA RTX" src="https://img.shields.io/badge/runs%20on-NVIDIA%20RTX-76b900?style=flat-square&logo=nvidia&logoColor=white">
  <img alt="12 GB cards supported with MOSS" src="https://img.shields.io/badge/from-12%20GB%20VRAM-76b900?style=flat-square&logo=nvidia&logoColor=white">
  <img alt="Apple Silicon Macs with MLX" src="https://img.shields.io/badge/Mac-Apple%20Silicon%20(MLX)-555555?style=flat-square&logo=apple&logoColor=white">
  <img alt="No Python" src="https://img.shields.io/badge/Python-none-3a3a3a?style=flat-square&logo=python&logoColor=white">
  <img alt="Faster than ComfyUI" src="https://img.shields.io/badge/vs%20ComfyUI-faster%20on%2010%20of%2012-2f7bf5?style=flat-square">
  <img alt="License: MIT OR Apache-2.0" src="https://img.shields.io/badge/license-MIT%20%2F%20Apache--2.0-3a3a3a?style=flat-square">
  <img alt="Status: beta, v0.1.2" src="https://img.shields.io/badge/status-beta%20v0.1.2-d69e2e?style=flat-square">
  <a href="https://github.com/CodyChuGit/ShotoPhopEX/stargazers"><img alt="GitHub stars" src="https://img.shields.io/github/stars/CodyChuGit/ShotoPhopEX?style=flat-square&logo=github"></a>
</p>

<p align="center">
  <a href="#-at-a-glance">At a glance</a> ·
  <a href="#-install">Install</a> ·
  <a href="#-install-with-an-agent">Agent install</a> ·
  <a href="#-features">Features</a> ·
  <a href="#-speed-on-every-device">Speed</a> ·
  <a href="#-will-it-run-on-my-computer">Your computer</a> ·
  <a href="#-models">Models</a> ·
  <a href="#-faq">FAQ</a>
</p>

<p align="center">
  💿 <a href="https://elasticstage.com/soundcloud/releases/whorehaus-ketamine-album"><b>Support me by buying my album</b></a>
  · or <a href="https://music.apple.com/us/artist/whorehaus/6817717768">listen to my album on Apple Music</a>
  · or on <a href="https://open.spotify.com/album/2ONFHybxfXt6XBqiMP5YQB">Spotify</a>
</p>

<br>

<p align="center">
  <img src="docs/images/genai/split-layers.gif" alt="Split into Layers on a Paris sidewalk café photo: three people at a small round table, a man behind them, a dog, a bicycle and wicker chairs each come out on their own layer, the Layers panel fills up, and hiding the layers one by one leaves the empty sidewalk, planters and café front" width="100%">
  <br>
  <sub><b>Split into Layers</b>: on a busy café scene, with Detail Medium and no subjects typed, the three people at the table, the man behind them, the dog, the bicycle, the chairs, tables and a cup each come out as their own cut-out layer over a repainted background, shown here hidden one by one until only the empty sidewalk is left. Recorded in the app on an RTX 5090; the 2.5-minute wait is sped up.</sub>
</p>

<br>

## ⚡ At a glance

ShotoPhopEX is a full layered photo editor (layers, masks, adjustment layers, type, vectors,
brushes, real PSD files) with Photoshop-style generative tools built in. Every model runs on your
own machine through a native Rust engine: our own CUDA kernels on an NVIDIA card, Apple's MLX on
an Apple Silicon Mac. Every result lands on its own masked layer, so the original pixels never change.

| | |
|---|---|
| **What you get** | Generative Fill, Edit, Remove, Expand, Angles, Face and Body Swap, Upscale, Split into Layers, Clown Pass, Select by text and text to image |
| **Where it runs** | On your own NVIDIA RTX card, from 12 GB of VRAM, on Windows 10 or 11 and Linux; on an Apple Silicon Mac with 16 GB ([Mac](#macos-dmg-apple-silicon)) |
| **What it doesn't need** | No cloud, no account, no credits, no Python, no ComfyUI |
| **Speed** | Matches or beats ComfyUI on the same GPU: a picture in 3 s, Upscale 2× in 24 s against ComfyUI's 44 s ([speed](#-speed-on-every-device)) |
| **Models** | Open weights you bring yourself (Krea 2, Qwen-Image-2.1, MOSS, FLUX 3 Image Klein, H3 Image, SAM 3.1), in ComfyUI's folder layout |
| **Status** | Beta, v0.1.2. Downloads for Windows, Linux and Apple Silicon Macs ([install](#-install)) |
| **Licence** | MIT or Apache-2.0 (the native engine's `qir` crate is Apache-2.0 only). Each model keeps its own licence |

- 🎨 **The tools artists use.** Start from a selection and a prompt; the app picks the model.
- ⚡ **Fast.** Our own int8 kernels, resident encoders and merged LoRAs.
- 🔒 **Local.** One app, with NVIDIA's libraries on a PC or MLX built in on a Mac. Image editing and AI
  inference run on your own computer, and your images are not uploaded. The app goes online only to
  download the models and CUDA libraries you ask for and to check GitHub for updates (Preferences ›
  General › Automatically Check for Updates turns that off); see the [FAQ](#-faq).
- 🤖 **Agent-ready.** Every action is a command, so the UI, the CLI and an MCP server drive the same 500+ commands.

## 🚀 Install

Download a build from the [**v0.1.2 release**](https://github.com/CodyChuGit/ShotoPhopEX/releases/latest).
Pick one file; none of them includes models (you add those on first launch).

| Download | For | Size |
|---|---|---|
| [`shotophopex-0.1.2-windows-x64.msi`](https://github.com/CodyChuGit/ShotoPhopEX/releases/download/v0.1.2/shotophopex-0.1.2-windows-x64.msi) | **Windows installer**: Start menu entry, uninstalls from Settings | 505 MB |
| [`shotophopex-0.1.2-windows-x64-portable.zip`](https://github.com/CodyChuGit/ShotoPhopEX/releases/download/v0.1.2/shotophopex-0.1.2-windows-x64-portable.zip) | **Windows portable**: extract and run, nothing installed | 562 MB |
| [`shotophopex-0.1.2-linux-x86_64.tar.gz`](https://github.com/CodyChuGit/ShotoPhopEX/releases/download/v0.1.2/shotophopex-0.1.2-linux-x86_64.tar.gz) | **Linux**: run from the folder, or install with `install.sh` | 630 MB |
| [`shotophopex-0.1.2-macos-aarch64.dmg`](https://github.com/CodyChuGit/ShotoPhopEX/releases/download/v0.1.2/shotophopex-0.1.2-macos-aarch64.dmg) | **Mac (Apple Silicon)**: drag to Applications | 127 MB |
| [`SHA256SUMS`](https://github.com/CodyChuGit/ShotoPhopEX/releases/download/v0.1.2/SHA256SUMS) | Checksums for the files above | |

**Check the download (optional).** Compare the file's hash with its line in `SHA256SUMS`:

```powershell
Get-FileHash .\shotophopex-0.1.2-windows-x64.msi   # Windows (PowerShell)
```
```sh
sha256sum -c SHA256SUMS --ignore-missing          # Linux, in the folder with both files
```

**SmartScreen.** The Windows files are not code-signed, so Windows shows **"Windows protected
your PC"** on first run. The warning means Windows cannot confirm who published the file; it does
not mean the file was checked and found safe. Download only from the
[release page](https://github.com/CodyChuGit/ShotoPhopEX/releases), compare the file's SHA-256
with `SHA256SUMS` (above), and only then click **More info › Run anyway**. Note that `SHA256SUMS`
comes from the same release page, so it catches a damaged download, not a compromised release.

### What you need

| | |
|---|---|
| | **PC with an NVIDIA RTX card** | **Mac** |
|---|---|---|
| **Chip** | NVIDIA RTX 30, 40 or 50 series with 12 GB or more (32 GB for every model at full speed) | Apple Silicon (M1 or newer) with 16 GB |
| **System** | Windows 10 or 11, x64, or Linux x86_64 (glibc 2.39 or newer, e.g. Ubuntu 24.04) | macOS 14 or newer |
| **Driver** | NVIDIA driver 580 or newer (CUDA 13); the CUDA libraries the app needs ship with it | nothing: MLX is built into the app |
| **Disk** | About 60 GB for the default models, about 15 GB for the MOSS-only set | About 25 GB for the Mac pack |

See [Will it run on my computer?](#-will-it-run-on-my-computer) for what each setup gets.

### macOS (`.dmg`, Apple Silicon)

`shotophopex-0.1.2-macos-aarch64.dmg` (about 130 MB, MLX built in, nothing else to install)
runs on an Apple Silicon Mac (M1 or newer) with macOS 14 or newer. It installs as **ShotoPhopEX**,
with its own app id and settings, so it sits happily next to an official PhotoCraft. What runs on
a Mac is in [Speed on every device](#-speed-on-every-device).

1. Open the `.dmg` and drag **ShotoPhopEX** onto **Applications**.
2. Open it from Applications. The app is not signed or notarized, so the first time macOS says
   **"ShotoPhopEX" Not Opened: Apple could not verify "ShotoPhopEX" is free of malware that may harm
   your Mac or compromise your privacy.** Click **Done** (not Move to Trash).
3. Open **System Settings › Privacy & Security**, scroll to **Security**, where it says
   **"ShotoPhopEX" was blocked to protect your Mac.**, and click **Open Anyway**. Confirm with your
   password or Touch ID, then click **Open**. macOS asks this only once.
4. If macOS instead says the app **"is damaged and can't be opened"**, clear the download flag
   in Terminal, then open it again:
   ```sh
   xattr -dr com.apple.quarantine /Applications/ShotoPhopEX.app
   ```
5. Open **Help › Get AI Models…** and take the **Mac pack**. It puts the models in
   `Documents/ShotoPhopEX/models`, so on first use macOS asks
   **"ShotoPhopEX" would like to access files in your Documents folder.** Click **Allow**.

### Windows installer (`.msi`)

1. Download `shotophopex-0.1.2-windows-x64.msi` and open it.
2. If SmartScreen shows **"Windows protected your PC"**, click **More info › Run anyway**.
3. Click through the wizard. It installs for your account only (no administrator needed) into
   `%LOCALAPPDATA%\Programs\ArtCraft\PhotoCraft`; tick **Install for all users** on the first
   page to put it in Program Files instead.
4. Start **ShotoPhopEX** from the Start menu.

Uninstall it from **Settings › Apps › Installed apps**. Your preferences and Generations library
stay in `%APPDATA%\Photocraft` until you delete them.

### Portable zip (`-portable.zip`)

1. Download `shotophopex-0.1.2-windows-x64-portable.zip`.
2. Right-click it › **Properties**, tick **Unblock**, then **OK**. Otherwise Windows may block the
   app's files.
3. Extract it anywhere (a USB drive works), for example `D:\ShotoPhopEX`.
4. Run `photocraft.exe`. If SmartScreen appears, click **More info › Run anyway**.

The zip runs in portable mode: preferences, presets and the Generations library are kept in a
`PhotoCraftData` folder next to the exe, and nothing is written to `%APPDATA%`. Delete
`portable.txt` to use the normal per-user folders instead. To remove it, delete the folder.

### First launch (both)

**Get the models.** **Help › Get AI Models…** downloads the right pack for your card into one
folder. Or bring your own in ComfyUI's layout: the [model table](#-models) lists every file, and
an existing ComfyUI `models` folder works as it is.

**Point the app at them.** Open **Edit › Preferences › AI Integrations**, set **Models
folder**, leave **Native runtime folders** empty (the bundled `runtime` folder is used), and press
**Generate**. A memory check on the first launch picks the right models for your card.

### Linux (`.tar.gz`)

1. Download `shotophopex-0.1.2-linux-x86_64.tar.gz` and extract it:
   `tar -xzf shotophopex-0.1.2-linux-x86_64.tar.gz`
2. Run it from the folder with `./shotophopex-0.1.2-linux-x86_64/bin/photocraft`, or install it
   with its menu entry and icon:
   ```sh
   cd shotophopex-0.1.2-linux-x86_64
   ./install.sh               # for your account, into ~/.local (no root)
   sudo ./install.sh /usr/local   # or for everyone
   ```
3. Start **ShotoPhopEX** from your app menu (or run `photocraft`, with `~/.local/bin` on `PATH`).

The CUDA libraries ship in `bin/runtime`, so only the NVIDIA driver is needed. Remove it with
`./install.sh --uninstall` (the same prefix you installed to); preferences stay in
`~/.config/photocraft`. Then do the first-launch steps above.

<details>
<summary><b>Build from source on Linux</b> (developers; the download above is all most people need)</summary>

You need an NVIDIA driver 580+, the CUDA Toolkit 13 (`nvcc`, with its `lib64` on the loader
path), Git, a C++ compiler, and Rust from [rustup](https://rustup.rs). Then:

```sh
# Debian/Ubuntu build dependencies for the editor (other distros: the same packages by their names)
sudo apt install build-essential pkg-config libxkbcommon-dev libwayland-dev libx11-dev libxrandr-dev libxi-dev libgl1-mesa-dev libgtk-3-dev
git clone --depth 1 https://github.com/NVIDIA/cutlass ~/src/cutlass
git clone https://github.com/CodyChuGit/ShotoPhopEX && cd ShotoPhopEX
export CUDA_COMPUTE_CAP=89            # 120 for RTX 50, 89 for RTX 40, 86 for RTX 30
export CUTLASS_DIR=~/src/cutlass/include
export CUDARC_CUDA_VERSION=13030
cargo build --release -p photocraft -p photocraft-cli --features native-diffusion
./target/release/photocraft
```

Then set the **Models folder** as in the first-launch steps. If the engine reports missing CUDA libraries, add
your toolkit's `lib64` folder (for example `/usr/local/cuda/lib64`) to `LD_LIBRARY_PATH`.
`packaging/linux/package-native.sh --cuda-lib <that lib64>` makes the release `.tar.gz`.

</details>

<details>
<summary><b>Build from source on Windows</b> (developers)</summary>

Needs Git, Rust (rustup, MSVC), Visual Studio 2022 Build Tools (C++), the CUDA Toolkit 13 and the
CUTLASS headers.

**1. Install the tools** (PowerShell, once):

```powershell
winget install Git.Git Rustlang.Rustup Nvidia.CUDA
winget install Microsoft.VisualStudio.2022.BuildTools --override "--quiet --wait --add Microsoft.VisualStudio.Workload.VCTools --includeRecommended"
git clone --depth 1 https://github.com/NVIDIA/cutlass C:\src\cutlass
```

**2. Build** (from an "x64 Native Tools Command Prompt for VS 2022"):

```bat
git clone https://github.com/CodyChuGit/ShotoPhopEX
cd ShotoPhopEX
set CUDA_COMPUTE_CAP=120
set CUTLASS_DIR=C:\src\cutlass\include
set NVCC_APPEND_FLAGS=-Xcompiler /Zc:preprocessor -Xcompiler /MD -std=c++17
set CUDARC_CUDA_VERSION=13030
cargo build --release -p photocraft -p photocraft-cli --features native-diffusion
```

`CUDA_COMPUTE_CAP` is 120 for the RTX 50 series, 89 for the 40 series and 86 for the 30 series.
`CUDARC_CUDA_VERSION=13030` is the newest CUDA API level the bindings know; keep it for any CUDA
13 toolkit. The first build takes a while, because it compiles the CUDA kernels too.

**3. Run it.** Start `target\release\photocraft.exe` and set **Models folder** as above, plus
**Native runtime folders** (your CUDA Toolkit's `bin\x64`).

**Make the release packages** (the zip and the MSI; the MSI needs WiX 5):

```powershell
pwsh packaging/windows/runtime.ps1 -Cuda "$env:CUDA_PATH\bin\x64"
pwsh packaging/windows/package.ps1 -Arch x64 -Native -SkipBuild
```

</details>

## 🤖 Install with an agent

Open a coding agent (Claude Code, Codex, or any agent with a terminal) and paste this:

```text
Install ShotoPhopEX on this computer from the latest release at
https://github.com/CodyChuGit/ShotoPhopEX/releases/latest, following the README's Install
section. On a PC, run nvidia-smi first and stop if there is no NVIDIA GPU with 12 GB or more;
on a Mac, stop unless it is Apple Silicon with 16 GB and macOS 14 or newer.
Check the download against SHA256SUMS, install it, start the app, and tell me to open
Help > Get AI Models… to download the models for my computer.
```

The agent can drive the app afterwards too, because every generative action is a command:

```sh
photocraft-cli run street.jpg \
  --cmd select.byText  --params '{"prompt":"the parked car"}' \
  --cmd generate.fill  --params '{"prompt":"a red vintage bicycle leaning on the wall"}' \
  --out street-bicycle.png

photocraft-cli mcp   # expose all 500+ commands, generative ones included, to an MCP agent
```

## ✨ Features

Every clip was recorded in the real app on one RTX 5090. The clips play back faster than real time; the time under each one is the real, measured time.
The same tools run on an Apple Silicon Mac, slower; [Speed on every device](#-speed-on-every-device) compares them side by side.
The photos were generated in the app too, so no stock images are involved. Times are warm.

### Generative Fill

<p align="center">
  <img src="docs/images/genai/krea-fill.gif" alt="Generative Fill with Krea 2 AnyPaint on a beach photo: a large lasso beside the woman is filled with a red and white striped parasol, taller than her, and a wooden lounger with a towel in its shade" width="100%">
</p>

Lasso some empty sand, ask for a parasol and a lounger, and Krea 2 AnyPaint paints them in at the right scale and light. **6.6&nbsp;s.**

### Generative Edit

<p align="center">
  <img src="docs/images/genai/generative-edit.gif" alt="The Generate panel in Edit mode: the prompt make the jacket red is typed, a live preview sharpens, and three red-jacket variations appear" width="100%">
</p>

Type what should change inside the selection ("make the jacket red") and watch the live preview sharpen. Three variations, each on its own masked layer. **5.1&nbsp;s.**

### Clothing edits

<p align="center">
  <img src="docs/images/genai/edit-clothing.gif" alt="A clothing edit: the jacket is selected, the Generate panel in Edit mode is asked to change it, and the person now wears a new jacket while everything else stays the same" width="100%">
</p>

Select by text "denim jacket", ask for black leather, and only the jacket changes: face, hoodie and background stay put. **7&nbsp;s.**

### Generative Remove

<p align="center">
  <img src="docs/images/genai/generative-remove.gif" alt="A rough selection around an object, then right-click, Generative Remove: the object disappears and the background continues behind it" width="100%">
</p>

Right-click a rough selection and choose Generative Remove. The bin is gone and the beach carries on behind it. **10&nbsp;s.**

### Generative Expand

<p align="center">
  <img src="docs/images/genai/expand.gif" alt="Generative Expand grows a portrait's canvas to the sides and the model continues the person's body and the scene past the old edges" width="100%">
</p>

Grow the canvas and the scene continues, people included, with an outpainting LoRA that keeps the original pixels in place. A 2 MP portrait grown to 3.6 MP in **32&nbsp;s.**

### Generative Angles

<p align="center">
  <img src="docs/images/genai/angles.gif" alt="Generative Angles on a vintage rangefinder camera: the same camera re-rendered from its left side, from a high angle and as a close-up" width="100%">
</p>

Move the camera after the shot: a side view, a high angle, a close-up, with the Multiple Angles LoRA on Qwen-Image-Edit-2511. **About 10&nbsp;s each.**

### Face and Body Swap

In Edit, pick **Swap › Face** or **Swap › Body** and drop a picture of the person to put in on
References. Alissonerdx's BFS LoRAs on Qwen-Image-2.1 keep the pose, light and scene of your
picture and take the face and hair (or the whole outfit and build) from the reference. The whole
re-rendered picture comes back as one layer, so nothing of the old person shows around the new one.
A face swap takes **about 5&nbsp;s** warm. Only swap people who agreed to it.

### Object Selection

<p align="center">
  <img src="docs/images/genai/object-select.gif" alt="The Object Selection tool hovering over a café scene: each object it would select lights up in its own colour, then a click selects one, and with Parts on it picks a head or hair instead of the whole person" width="100%">
</p>

Hover, and what a click would take lights up in its own colour once the pointer rests. Turn on **Parts** to pick a head or the hair instead of the whole person. **0.45&nbsp;s.**

### Select Subject

<p align="center">
  <img src="docs/images/genai/select-subject.gif" alt="Select, Subject: SAM 3.1 finds the woman in the photo and draws marching ants around her in about two seconds" width="100%">
</p>

One click and SAM 3.1 finds the subject. **0.6&nbsp;s** warm, 2.2 s cold.

Switch the selection tool's options bar from **Fast** to **High Quality** and Qwen-Image-2.1 draws the subject's matte instead: cleaner hair, fur and glass edges, and it keeps what the subject holds. **About 8.5&nbsp;s** warm. Needs Allow Research-Only Models.

### Clown Pass

<p align="center">
  <img src="docs/images/genai/clown-pass.gif" alt="Clown Pass: every person and object in the photo is selected at once and placed on its own coloured layer inside a Clown Pass group" width="100%">
</p>

Every person and thing in the picture on its own colour-coded, edge-matted layer: the ID pass compositors know. 40 layers from a busy café in **about 10&nbsp;s.**

### Image Quality

<p align="center">
  <img src="docs/images/genai/quality.jpg" alt="The same prompt and seed at Image Quality Fast, Balanced and Best, side by side, with each one's time" width="100%">
</p>

One switch trades seconds for detail: **Fast**, **Balanced** or **Best**, up to Krea 2 at about 2 MP (1440²). Same prompt and seed in all three.
Balanced and Best run Krea 2 on the creator kit's 9-step detail schedule. On an RTX 50-series card, Fast and Balanced load the 4-bit NVFP4 Krea 2 (7.7 GB instead of 13.1 GB) when it is installed; Best keeps the full model.

### Every feature

| Feature | What it does | Default model | Warm time, RTX 5090 |
|---|---|---|---|
| **Generate Image** | Text to image into a new layer or document, with optional reference pictures, at Fast, Balanced or Best | Krea 2 Turbo (Qwen-Image-2.1, MOSS-Image, FLUX 3 Image Klein selectable) | **3.0 s** Fast · 5.4 s Balanced · 9.2 s Best |
| **H3 Image** | Large, detailed pictures, 4 MP by default and up to about 8 MP, from the model picker | P-H3-Image (MiniMax H3, int8) | 15.6 s at 2048² |
| **MOSS-Image** | Photographic pictures on the realism recipe (res_2s, 20 steps, a real negative prompt) | MOSS-Image | about 15 s |
| **Image from a reference** | A new picture steered by up to ten references | Qwen-Image-2.1 | **5.2 s** |
| **Generative Fill** | Repaint the selection from a prompt, on a masked layer, with variations | Qwen-Image-2.1 (Krea 2 AnyPaint selectable) | **3.2 s** · 6.6 s AnyPaint at 0.6 MP |
| **Fill from a reference** | Repaint the selection with what a reference picture shows | Qwen-Image-2.1 edit | 9.6 s |
| **Remove · Generative Remove** | One stroke or a selection: the object is found, named and removed with its shadow; the best of two tries is kept | Qwen-Image-2.1 edit + SAM 3.1 | **4.3 s** (10.2 s from a lasso) |
| **Generative Edit** | Change what is in the picture by instruction ("make the jacket leather") | Qwen-Image-2.1 (MOSS Edit Turbo on small cards) | **5.1 s** (7.1 s with a text selection) · 3.8 s MOSS Edit Turbo |
| **Generative Expand** | Grow the canvas and continue the scene, people included | Qwen-Image-2.1 + Outpaint LoRA | about 10 s at 1 MP · 32 s to 3.6 MP |
| **Split into Layers** | Every subject on its own matted layer, nearest on top, over a repainted background; Rough, Medium or Fine detail | SAM 3.1 + ViTMatte + fill | 4.2 s for one subject · 3–3.5 min for a busy 2 MP scene |
| **Clown Pass** | Everything in the picture on its own colour-coded, edge-matted layer, no fills | SAM 3.1 + ViTMatte | **9.5 s** (40 layers, 2 MP) |
| **Remove Background** | A soft alpha matte around the subject, as a layer mask | SAM 3.1 + ViTMatte | **0.45 s** |
| **Select Subject / by text / by point** | Open-vocabulary selection: "the red car", "eye:2", a click, or a part of an object | SAM 3.1 | **0.3 s** |
| **Generative Angles** | Orbit a camera around the subject (8 directions, 4 heights, 3 distances) | Qwen-Image-Edit-2511 + Multiple Angles LoRA | 10.3 s |
| **Face and Body Swap** | Put the face and hair, or the whole person, from a reference onto the person in the picture | Qwen-Image-2.1 edit + BFS LoRAs | about 5 s (face) |
| **Generative Upscale 2×** | Enlarge with new detail on a few large tiles, staying true to the original | Qwen-Image-2.1 edit + Restore LoRA | **24.2 s** |
| **Prompt Enhance** | Rewrites a short prompt into a full one, reading the picture | Qwen3-VL | ~1–2 s |

Times are warm, measured in the app at about 1 MP unless the row says otherwise (2026-10-28 to 2026-11-06); every device side by side is in [Speed on every device](#-speed-on-every-device). **Bold** means faster than ComfyUI on the
same GPU or a feature ComfyUI has no matching graph for. Every feature also takes **LoRAs** from
your models folder, and Qwen-Image-Edit-2511 with its Lightning LoRAs is selectable for Fill, Edit,
Remove and Expand.

<details>
<summary><b>How it feels in the app</b></summary>

- **Window › Generate** is the panel in the dock: a switch for Image, Fill, Edit or Expand, then
  References (drop pictures on it), Prompt and Settings (model, quality, size, count), and one
  **Generate** button (Ctrl+Enter). Auto names the model it will use.
- **Image Quality** is one switch: Fast (the default), Balanced, or Best (Krea 2 at about 2 MP,
  Qwen-Image-2.1 at 40 steps with CFG 3).
- **Live preview** paints the picture on the canvas as it forms, at no measurable cost.
- **Under any selection**, a task bar offers Fill or Edit right where you are working, and the
  right-click menu has Generative Fill and Generative Remove.
- **The Object Selection tool (W)** waits until the pointer settles, tints what a click would
  take in a colour of its own per object, and with **Parts** picks a piece (a head, the hair).
- **Layer › Split into Layers** asks only one thing: Rough, Medium or Fine.
- **The Variations strip** keeps the last runs as tiles: keep one, drop one, or ask for more.
- **Window › Generations** is the library of every run, with Recreate, Place, Save and Copy prompt.
- **The engine dot** in the status bar shows the worker's state, with Start, Stop, Purge models
  and Show log.

</details>

## 📊 Speed on every device

Every tested computer gets the same job: the same 1024×1024 kitchen photo, the same prompts,
seed 42 and Image Quality Fast. Each device uses the model its memory check picks, named on its
bar. Each task is timed as one cold run, then the median of three warm runs, in the released app.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/images/genai/bench-devices-dark.svg">
    <img alt="Seconds per result on an RTX 5090 and a MacBook Air M1, same picture and settings. Select by text 0.3 s vs 18 s, Generate Image 2.8 s vs 3.3 min, Fill 1.4 s vs 114 s, Remove 9.1 s vs 6.6 min, Edit 5.5 s vs 6.5 min, Expand 3.3 s vs 6.6 min, Split into Layers 17 s vs 10.5 min, Clown Pass 7.6 s vs 3.2 min, Prompt Enhance 2.4 s vs 27 s. RTX 3090 in lean memory mode: Select by text 0.8 s, Generate Image 23 s, Fill 3.5 s, Remove 9.2 s, Edit 21 s, Expand 21 s, Split 51 s, Clown Pass 12.8 s, Prompt Enhance 3.6 s." src="docs/images/genai/bench-devices-light.svg" width="100%">
  </picture>
</p>

| Task (1024², warm) | RTX 5090 (32 GB) | RTX 3090 (24 GB, lean mode) | MacBook Air M1 (16 GB) |
|---|---:|---:|---:|
| Select by text | **0.33 s** · SAM 3.1 | 0.79 s · SAM 3.1 | 17.9 s · SAM 3.1 |
| Generate Image | **2.8 s** · Krea 2 Turbo | 23 s · Krea 2 Turbo | 195 s · MOSS Turbo |
| Generative Fill | **1.4 s** · Qwen-Image-2.1 | 3.5 s · Qwen-Image-2.1 | 114 s · Klein 4-bit |
| Generative Remove | **9.1 s** · Qwen-Image-2.1 edit | 9.2 s · Qwen-Image-2.1 edit | 396 s · Klein 4-bit |
| Generative Edit | **5.5 s** · Qwen-Image-2.1 edit | 21 s · Qwen-Image-2.1 edit | 392 s · MOSS Edit Turbo |
| Generative Expand (to 1536×1024) | **3.3 s** · Qwen-Image-2.1 + Outpaint | 21 s · Qwen-Image-2.1 + Outpaint | 393 s · Klein + Outpaint |
| Split into Layers (Medium) | **17 s** · SAM 3.1 + Qwen-Image-2.1 | 51 s · SAM 3.1 + Qwen-Image-2.1 | 633 s · SAM 3.1 + Klein |
| Clown Pass | **7.6 s** · SAM 3.1 | 12.8 s · SAM 3.1 | 192 s · SAM 3.1 |
| Prompt Enhance | **2.4 s** · Qwen3-VL | 3.6 s · Qwen3-VL | 27 s · Qwen3.5-9B |

Measured 2026-11-07 to 2026-11-13; the RTX 5090 and the Mac on v0.1.1. The RTX 5090 ran driver 621.14 on Windows 10. The
MacBook Air M1 ran macOS 26; it has no fan, so long runs slow down as it warms up. With 16 GB, the
Mac runs Edit at 768² and Expand at 928×624 inside the model, then scales the result to the
canvas. The RTX 3090 numbers come from the next release's lean memory mode, which loads the
models one at a time with an 8-bit text encoder (driver 621.14, Windows 10, the card also drives
the desktop). In v0.1.1 every image model runs out of memory on a 24 GB card. Remove Background is left out: with no prompt, it found no single subject in this busy
kitchen on any device.

**On a Mac** the models run on Apple's GPU through [MLX](https://github.com/ml-explore/mlx),
which is compiled into the app, so there is no Python, Homebrew or Xcode to install. Not on the Mac
yet: **Generative Angles**, Upscale, Image and Fill from a reference, and the big Krea 2 and
Qwen-Image-2.1 models. Klein runs from mflux's 4-bit MLX files. Like every model it is
bring-your-own, and it comes under the FLUX Kommunity License.

<details>
<summary><b>Against ComfyUI on the same RTX 5090</b></summary>

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/images/genai/bench-5090-dark.svg">
    <img alt="Bar chart of warm seconds per result on an RTX 5090, native engine against ComfyUI. Select by text 0.3 vs 0.6 s, Generative Fill 3.2 vs 3.3, Krea 2 text to image 3.8 vs 4.0, Qwen-Image-2.1 text to image 3.9 vs 4.2, Edit 5.1 vs 5.6, Remove Background 5.1 vs 5.5, Image from a reference 5.2 vs 5.6, 2511 edit 7.3 vs 8.4, Upscale 2x 24.2 vs 44.1." src="docs/images/genai/bench-5090-light.svg" width="100%">
  </picture>
</p>

Same model, same seed, same settings and the same picture on both routes, one route on the GPU at
a time. "Warm" is the second request with a new seed (a repeated request would hit ComfyUI's
cache). ComfyUI ran with `--fast fp8_matrix_mult`.

| Feature (864×1152, warm) | ShotoPhopEX | ComfyUI | Speed-up |
|---|---:|---:|---:|
| Select by text (SAM 3.1) | **0.3 s** | 0.6 s | 2.0× |
| Generative Fill (Qwen-Image-2.1) | **3.2 s** | 3.3 s | 1.03× |
| Text to image (Krea 2 Turbo, 8 steps) | **3.8 s** | 4.0 s | 1.05× |
| Text to image (Qwen-Image-2.1, 25 steps) | **3.9 s** | 4.2 s | 1.08× |
| Generative Edit (Qwen-Image-2.1) | **5.1 s** | 5.6 s | 1.10× |
| Remove Background (2.1 matte) | **5.1 s** | 5.5 s | 1.08× |
| Image from a reference (Qwen-Image-2.1) | **5.2 s** | 5.6 s | 1.08× |
| 2511 Angles (4 steps) | **4.4 s** | 4.5 s | 1.02× |
| 2511 edit (Lightning, 8 steps) | **7.25 s** | 8.4 s | 1.16× |
| 2511 full-quality edit (40 steps, CFG 4) | 86.8 s | 81.9 s | 0.94× |
| Generative Upscale 2× | **24.2 s** | 44.1 s | 1.82× |
| MOSS-Image (1024², 50 steps) | 11.0 s | 10.8 s | 0.98× |

Measured on an RTX 5090 (32 GB, Windows 11) on 2026-10-28 and 29, on one machine, by the
project itself; the ComfyUI version and NVIDIA driver were not recorded, so treat these as
indicative, not as an independent benchmark. Your numbers will differ with other cards, drivers
and settings. Remove Background has since
moved to SAM 3.1 + ViTMatte (0.45 s). Split into Layers, Clown Pass and the MOSS Turbo routes have
no ComfyUI graph to compare against, so they are only in the device comparison above.

</details>

<details>
<summary><b>What makes it fast</b></summary>

Qwen-Image-2.1 runs as an int8 ConvRot DiT built once from the bf16 weights and cached, through
our own kernels and a flash-attention path. The text encoder stays resident between requests,
the conditioning is cached when only the seed changes, and LoRAs are merged into the resident
int8 weights once instead of costing a side path every step. Qwen-Image-Edit-2511 runs
SageAttention2 (INT8 attention) on every block where it holds the picture, and Upscale works on
fewer, larger tiles. The VAE decoder works in bounded blocks at 2 MP, so a Best-quality picture
no longer spills out of VRAM while Krea 2 stays loaded. MOSS Edit caches its reference keys and values once per edit. Outputs were
checked against the ComfyUI route at every step (within 0.06/255, or byte-identical).

</details>

## 💻 Will it run on my computer?

ShotoPhopEX is tuned on an RTX 5090 first. Smaller cards get a real option too, **MOSS Turbo**
for pictures and **MOSS Edit Turbo** for edits, both Apache-2.0 and both inside about 12 GB, and
Apple Silicon Macs run MOSS and FLUX 3 Image Klein on MLX.

**Tested on**

| Setup | Role |
|---|---|
| **RTX 5090** (32 GB) | the reference build |
| **RTX 3090** (24 GB) | the 24 GB tier, in lean memory mode from the next release |
| **MacBook Air M1** (16 GB) | the Mac reference |

All three run the same test, compared in [Speed on every device](#-speed-on-every-device).

| Your computer | What Auto uses | Status |
|---|---|---|
| **32 GB** (RTX 5090) | Krea 2 Turbo and Qwen-Image-2.1, everything resident, warm-up at launch | 🟢 the reference build |
| **24 GB** (RTX 3090, 4090) | the same models, one image family loaded at a time | 🟢 tested on a 3090 in lean memory mode since v0.1.2 (in v0.1.1 the image models ran out of memory) |
| **12–16 GB** (3060 12 GB, 4070, 4080, 5080) | MOSS Turbo for pictures, MOSS Edit Turbo for edits, SAM 3.1 for selection; with the optional FLUX 3 Image Klein extra, Klein for Edit and Expand | 🟡 works in 12 GB mode; peak 11.4–12.0 GiB. Klein on CUDA is new: tested on an RTX 3090 (picture 21 s, edit 46 s, expand 33 s at about 1 MP), not yet at 12 GB |
| **Mac, 16 GB** (Apple Silicon) | MOSS Turbo, MOSS Edit and FLUX 3 Image Klein on MLX ([speed](#-speed-on-every-device)) | 🟡 works on an M1 Air; `.dmg` since v0.1.1 |
| **8 GB** | selection tools (SAM 3.1 needs about 1.6 GB); a smaller "super MOSS" is research | ⚪ research |

A **memory check at first launch** reads your card's (or Mac's) memory and picks these defaults for you;
bigger models get a "may not fit" badge instead of being hidden, and **Preferences › AI
Integrations › Memory profile** lets you choose another.
Nothing is ever locked: every model is bring-your-own and selectable on any card or Mac.

## 🧠 Models

The app ships no weights. You bring them, under each model's own licence, into one folder in
ComfyUI's layout. Most files come from the Comfy-Org repacks on Hugging Face.

**Core (24 GB and up)**

| Folder | File | From | Used for |
|---|---|---|---|
| `diffusion_models/` | `krea2_turbo_fp8_scaled.safetensors` | `Comfy-Org/Krea-2` | Generate Image (the default), AnyPaint fill |
| `text_encoders/` | `qwen3vl_4b_fp8_scaled.safetensors` | `Comfy-Org/Krea-2` | Krea 2's text encoder, Prompt Enhance |
| `vae/` | `qwen_image_vae.safetensors` | `Comfy-Org/Qwen-Image_ComfyUI` | Krea 2 and 2511 |
| `loras/` | `krea2_anypaint_rank32.safetensors` | `yijunwang2/krea2-anypaint` | Generative Fill (AnyPaint) |
| `diffusion_models/` | `qwen_image_2.1_int8_convrot.safetensors` (or `_bf16`) | `Comfy-Org/Qwen-Image-2.1` | Fill, Edit, Expand, Remove, Upscale, Best quality |
| `text_encoders/` | `qwen3vl_8b_int8_convrot.safetensors` (or `_bf16`) | `Comfy-Org/Qwen-Image-2.1` | the 2.1 text encoder |
| `vae/` | `qwen_image_2.1_vae_bf16.safetensors` | `Comfy-Org/Qwen-Image-2.1` | 2.1's VAE (with alpha) |
| `loras/` | `qwen-image-2.1-outpaint-v2.safetensors`, `qwen-image-2.1-outpaint.safetensors` | `ausboss/Qwen-Image-2.1-Outpaint-LoRA` | Generative Expand |
| `loras/` | `qwen-image-2.1-restore.safetensors` | `ausboss/Qwen-Image-2.1-Restore-LoRA` | Upscale |
| `checkpoints/` | `sam3.1_multiplex_fp16.safetensors` | `Comfy-Org/sam3.1` | every Select, Split, Clown Pass, Remove |
| `vitmatte/` | `model.safetensors` + `config.json` | `hustvl/vitmatte-base-composition-1k` | hair-fine edges for Split, Clown Pass, Remove Background |

**Low-VRAM set (12–16 GB)**

| Folder | File | From | Used for |
|---|---|---|---|
| `diffusion_models/` | `kromoss_int8_convrot.safetensors` | `lodestones/Kromoss` | MOSS Turbo |
| `loras/` | `kromoss-8-steps-dmd2-lora.safetensors` | `lodestones/Kromoss` (`8-steps-dmd2-lora`) | MOSS Turbo and MOSS Edit Turbo at 8 steps |
| `diffusion_models/` | `moss_image_sft_int8_convrot.safetensors` | `Comfy-Org/MOSS-Image` | MOSS-Image and MOSS Edit |
| `loras/` | `moss-image-edit/adapter_model.safetensors` + `adapter_config.json` | `chinoll/Moss-Image-Edit` | MOSS Edit and MOSS Edit Turbo |
| `text_encoders/` | `qwen3.5_9b_int8_convrot.safetensors`, plus `qwen35_tokenizer/tokenizer.json` | `Comfy-Org/MOSS-Image`; the tokenizer from `OpenMOSS-Team/MOSS-Image-SFT` | MOSS's text encoder |
| `vae/` | `flux2-vae_small.safetensors` | `Comfy-Org/MOSS-Image` | MOSS, and Klein |

**Mac pack (Apple Silicon, about 25 GB)**

Get AI Models downloads these for you; MOSS Turbo here is MOSS-Image with a 4-step LoRA, and
SAM 3.1 and ViTMatte are the same files as above.

| Folder | File | From | Used for |
|---|---|---|---|
| `diffusion_models/` | `moss_image_sft_int8_convrot.safetensors` | `Comfy-Org/MOSS-Image` | MOSS Turbo and MOSS Edit |
| `loras/` | `moss_image_sft_4step_v2.0.safetensors` | `akhaliq/MOSS-Image-SFT-4-steps` | MOSS Turbo at 4 steps |
| `loras/` | `moss-image-edit/adapter_model.safetensors` + `adapter_config.json` | `chinoll/Moss-Image-Edit` | MOSS Edit |
| `text_encoders/`, `vae/` | `qwen3.5_9b_int8_convrot.safetensors` + tokenizer, `flux2-vae_small.safetensors` | as in the low-VRAM set | MOSS, Enhance; the VAE for Klein too |
| `mlx/flux-3-image-klein-q4/` | `transformer/`, `text_encoder/` | `mflux-community/flux-3-image-klein-mflux-q4` | Klein: Generate, Edit, Fill, Remove, Expand, Split |
| `loras/` | `flux-3-image-klein-outpaint.safetensors` | `ausboss/FLUX-3-Image-Klein-Outpaint-LoRA` | Generative Expand on Klein |

**Optional extras**

| Folder | File | From | Used for |
|---|---|---|---|
| `diffusion_models/` | `qwen_image_edit_2511_fp8mixed.safetensors` | `Comfy-Org/Qwen-Image_ComfyUI` | the 2511 routes |
| `text_encoders/` | `qwen_2.5_vl_7b_fp8_scaled.safetensors` | `Comfy-Org/Qwen-Image_ComfyUI` | every 2511 route |
| `loras/` | `Qwen-Image-Edit-2511-Lightning-8steps-V1.0-bf16.safetensors`, `…-4steps-…` | `lightx2v/Qwen-Image-Edit-2511-Lightning` | 2511 at 8 or 4 steps |
| `loras/` | `qwen-image-edit-2511-multiple-angles-lora.safetensors` | `fal/Qwen-Image-Edit-2511-Multiple-Angles-LoRA` | Generative Angles |
| `loras/` | `krea2_style_reference.safetensors` | `ostris/krea2_turbo_style_reference` | Krea 2 style reference |
| `vae_approx/` | `taew2_1.safetensors`, `taeqi2_1.safetensors` | madebyollin (MIT) | Sharp live previews |
| `diffusion_models/` | `flux3-image-klein-int8-convrot.safetensors` | `black-forest-labs/flux-3-image-klein-comfy` (gated: accept on Hugging Face) | Klein Edit and Expand on 8–16 GB cards (Windows, Linux) |
| `text_encoders/` | `qwen3vl_4b_fp8_scaled.safetensors` | `Comfy-Org` (the Krea 2 file) | Klein's text encoder |
| `loras/` | `flux-3-image-klein-outpaint.safetensors` | `ausboss/FLUX-3-Image-Klein-Outpaint-LoRA` | Generative Expand on Klein |
| `diffusion_models/` | `krea2_turbo_nvfp4.safetensors` | `Comfy-Org/Krea-2` | Krea 2 Fast and Balanced on RTX 50-series cards |
| `loras/` | `bfs_head_v1.1_qwen_2.1.safetensors`, `bfs_body_swap_v1.0_qwen_2.1.safetensors` | `Alissonerdx/BFS-Best-Face-Swap` | Face and Body Swap |
| `diffusion_models/`, `text_encoders/`, `vae/` | `p-h3-image_int8_convrot.safetensors`, `p-h3-image_text_encoder_int8_convrot.safetensors`, `p-h3-image_vae_bf16.safetensors` | `PrunaAI/P-H3-Image-Comfy` | H3 Image (32 GB cards) |

**Licences matter.** Model weights are not part of ShotoPhopEX and are not covered by its
licence. Qwen-Image-2.1, its VAE and its Outpaint, Restore and Viggle LoRAs are under the Qwen
Research License (non-commercial; commercial use needs a licence from Alibaba). Krea 2 and its
AnyPaint and style LoRAs are under the Krea 2 Community License (commercial use only below US$1M
annual revenue, plus Krea's use policy); the Krea 2 General Edit LoRA adds its author's own
non-commercial licence. SAM 3.1 is under Meta's SAM License (commercial use allowed; no military,
weapons or trade-control-restricted uses). FLUX 3 Image Klein and its LoRAs (the Mac's Fill and Expand, and Edit and Expand on 8–16 GB cards) are under the FLUX Kommunity
License. H3 Image is under the MiniMax H3 Community License, which excludes the EU, the UK, South Korea and the USA,
needs MiniMax's OK above US$1M yearly revenue or for a hosted service, and asks for "Powered by MiniMax H3". The BFS swap
LoRAs are MIT. Kromoss, MOSS-Image, Qwen-Image-Edit-2511, the
Lightning, Angles and Object Remover LoRAs and ViTMatte are Apache-2.0. The MOSS Edit adapter
states no licence at all. **Get AI Models** lists the licence of every file it is about to
download, with a link, and downloads only after you accept them. Details and sources:
[`docs/compliance/MODEL_LICENSES.md`](docs/compliance/MODEL_LICENSES.md); sizes, hashes and VRAM:
[`docs/comfy/models.md`](docs/comfy/models.md).

## 🗺️ Roadmap

- [x] Every generative feature native in Rust: no ComfyUI, no Python, no ONNX Runtime
- [x] Matching or beating ComfyUI's speed on every default feature
- [x] LoRAs on every route, merged into the resident weights
- [x] Live previews while generating, at no measurable cost
- [x] Split into Layers on SAM 3.1 + fills, with a Rough / Medium / Fine scale
- [x] Clown Pass, Generative Remove, Object Selection with Parts
- [x] Image Quality Fast / Balanced / Best that really changes the render
- [x] MOSS Turbo and MOSS Edit Turbo: a 12 GB mode
- [x] **Memory check at first launch** that picks models for your card
- [x] **One-click Get AI Models** (Help menu) that downloads the right pack for your card
- [x] Generative Angles on Qwen-Image-Edit-2511 with the Multiple Angles LoRA
- [x] A security pass on the app's own code (automation folders, model file parsing, downloads), with fuzz targets
- [x] Best quality at 2 MP without the slow decode: the Krea 2 VAE decode at 1440² went from 14–45 s to 0.47 s
- [x] **The first release, v0.1.0:** Windows installer, portable zip and Linux `.tar.gz`
- [ ] **Split into Layers on busy scenes:** some people can still stay in the background; a mask-aware remover is next
- [x] **24 GB cards (RTX 3090 / 4090):** lean memory mode fits every image model in 24 GB (benchmarked on a 3090); ships in the next release
- [ ] 4-bit weights for 16 GB cards
- [x] **Mac** (MLX, Apple Silicon, 16 GB): `.dmg` since v0.1.1, with MOSS, Klein and SAM 3.1
- [ ] **Mac Angles**

**What's next**

| Step | What | Built on |
|---|---|---|
| 1 | **ControlNet**, native in Rust, with its own panel: guide a picture by pose, depth, edges or lines | [Qwen-Image-2.1 Fun ControlNet Union](https://huggingface.co/alibaba-pai/Qwen-Image-2.1-Fun-Controlnet-Union) |
| 2 | **Pose posing**: drag a 3D armature (or hands, or several figures) into place instead of hunting for a pose image; the armature is only a front end, and ControlNet does the generating | step 1 |
| 3 | **Apple Silicon** (in parallel with 1 and 2): MOSS, Klein and SAM 3.1 already run on MLX; next are speed, Enhance that reads the picture, and Angles | the MOSS stack, FLUX 3 Image Klein |
| 4 | **Style tuning**: LoRA and checkpoint tuning for better photoreal, anime and illustration output | every route's LoRA loading |
| 5 | **Live paint**: generation that follows your brush in real time, locally | the live preview path, Krea 2 / MOSS Turbo |

## 🏗️ How it works

```mermaid
flowchart LR
    A["Editor · CLI · MCP"] --> B["Commands<br/>generate.* select.*"]
    B --> C["Native worker<br/>Rust + CUDA or MLX"]
    D[("Models folder")] -.-> C
    C --> E["Masked layer"]
```

- **Everything is a command.** `generate.fill`, `generate.image`, `generate.edit`,
  `generate.expand`, `generate.splitLayers`, `generate.clownPass`, `select.byText` and the rest
  have parameter docs, tests and undo, like every other command in the editor.
- **Non-destructive.** A result lands on a new layer with a mask cut from the selection, and the
  prompt, seed and model are recorded so it can be reproduced or varied.
- **Never block, never crash.** Generation runs as a background job with progress and cancel. A
  missing model or a stopped worker is a sentence in the app, not a crash.
- **One process for the models.** The worker owns loading and residency, so the editor stays
  responsive and a model's memory is freed when you ask.

Start with [`docs/comfy/README.md`](docs/comfy/README.md) for the fork's documentation and
[`docs/comfy/architecture.md`](docs/comfy/architecture.md) for the design.

## 🖌️ The editor underneath

Everything [PhotoCraft](https://github.com/storytold/photocraft) does is still here: layers, masks,
adjustment layers, layer styles, live type, vectors, brushes, filters, real PSD and PSB files, and
a GPU compositor on wgpu.

<p align="center">
  <img src="docs/images/photocraft-demo.jpg" alt="ShotoPhopEX editing Hokusai's The Great Wave: type layers, a drop shadow, Vibrance and Curves adjustment layers, and the Curves editor over the histogram" width="100%">
</p>

<details>
<summary><b>🖼️ More of the editor</b>: masks, layer styles, adjustment layers, filters</summary>

<p align="center">
  <img src="docs/images/photocraft-masks.jpg" alt="An elliptical selection around a face, and a Hue/Saturation layer with a mask that turns everything outside it gray" width="100%">
</p>

**Masks and selections**, which the generative tools build on.

<p align="center">
  <img src="docs/images/photocraft-layer-styles.jpg" alt="The Layer Style dialog editing an Outer Glow on a type layer over the Earthrise photograph" width="100%">
</p>

**Layer styles and type**, saved to real PSD files.

<p align="center">
  <img src="docs/images/photocraft-adjustments.jpg" alt="Levels and Vibrance adjustment layers on Monet's Impression, Sunrise, with the Levels editor and the Histogram panel" width="100%">
</p>

**Adjustment layers**, all non-destructive.

<p align="center">
  <img src="docs/images/photocraft-filters.jpg" alt="The Twirl filter dialog previewing live inside an elliptical selection on The Starry Night" width="100%">
</p>

**Filters** with live previews.

</details>

<details>
<summary><b>Show every tool</b></summary>

<h4>🧰 72 tools</h4>

Move · Artboard · Rectangular and Elliptical Marquee · Single Row Marquee · Single Column Marquee · Selection Brush · Lasso · Polygonal Lasso · Magnetic Lasso · Object Selection · Quick Selection · Magic Wand · Crop · Perspective Crop · Slice · Slice Select · Frame · Eyedropper · Color Sampler · Ruler · Note · Count · Remove · Spot Healing Brush · Healing Brush · Patch · Content-Aware Move · Red Eye · Brush · Pencil · Mixer Brush · Color Replacement · Clone Stamp · Pattern Stamp · History Brush · Art History Brush · Eraser · Background Eraser · Magic Eraser · Gradient · Paint Bucket · Outline Fill · Blur · Sharpen · Smudge · Adjustment Brush · Dodge · Burn · Sponge · Pen · Freeform Pen · Curvature Pen · Add Anchor Point · Delete Anchor Point · Convert Point · Horizontal and Vertical Type · Horizontal and Vertical Type Mask · Path Selection · Direct Selection · Rectangle · Ellipse · Triangle · Polygon · Star · Line · Custom Shape · Hand · Rotate View · Zoom

</details>

The full feature list, file formats and platform notes are in upstream's
[README](https://github.com/storytold/photocraft#readme).

## ❓ FAQ

<details>
<summary><b>Does anything go to the cloud?</b></summary>

Your images don't. Image editing and AI inference run locally on your device: the models run in
a worker process on your own GPU, read from your own folder, and images are not uploaded for
inference. There is no account, no telemetry, no crash reporting and no credit counter.

The app does use the network for a few things you can see:

- **Get AI Models** downloads model files from Hugging Face and, on Windows, NVIDIA's CUDA
  libraries from NVIDIA, when you press Download (a Hugging Face token, if you type one, is sent
  only to Hugging Face and never saved).
- **Update check**: at launch it asks GitHub for the latest ShotoPhopEX release (Preferences ›
  General › Automatically Check for Updates turns it off); installing an update downloads it from GitHub.
- Things you start yourself: downloading an app icon from a URL, printing to a network printer,
  opening links in your browser.
- **Agent control** (`--control`, MCP) listens only on `127.0.0.1` and needs a token; it is off
  unless you start it.

Each of those requests reveals your IP address to the server it goes to, as any download does.

</details>

<details>
<summary><b>Do I need ComfyUI or Python?</b></summary>

No. The engine is native Rust, with its own CUDA kernels on a PC and MLX on a Mac. It only borrows ComfyUI's folder layout,
so if you already have a ComfyUI `models` folder you can point the app at it and reuse the files.

</details>

<details>
<summary><b>My card has 12 or 16 GB. Will it work?</b></summary>

Yes, with the low-VRAM set: MOSS Turbo for pictures, MOSS Edit Turbo for edits and SAM 3.1 for
selection, which peak at about 12 GiB. The larger models stay selectable; they may not fit.

</details>

<details>
<summary><b>Does it run on a Mac?</b></summary>

Yes, on Apple Silicon (M1 or newer) with 16 GB and macOS 14 or newer, through MLX built into the
app. It is slower than an RTX card and Angles isn't there
yet; see [Speed on every device](#-speed-on-every-device).

</details>

<details>
<summary><b>Can I use my own models and LoRAs?</b></summary>

Yes. Every model is bring-your-own, and every route accepts LoRAs from your `loras` folder. The
app never locks a model behind a licence switch; you are responsible for each model's own licence
(Get AI Models shows them before it downloads anything).

</details>

<details>
<summary><b>Is it a Photoshop replacement?</b></summary>

No. ShotoPhopEX is a fork of [PhotoCraft](https://github.com/storytold/photocraft), the open-source
clean-room editor by the [ArtCraft](https://github.com/storytold) team. The editor (layers, masks,
PSD support, the tools and the Photoshop-style workflow) is their project, and responsibility for
it lies with the original repository. This fork makes no claim of ownership of, or association
with, Adobe Photoshop; the name is only used to describe the workflows it follows.

The additions in this fork are purely generative AI: the native engine, the Generate panel and the
generative tools. They are open source under the same MIT or Apache-2.0 licences, and every model
they run keeps its own licence (see [Models](#-models)).

It is a first beta, so expect rough edges and report them in
[Issues](https://github.com/CodyChuGit/ShotoPhopEX/issues).

</details>

## 🤝 Contributing

Issues and pull requests are welcome on
[CodyChuGit/ShotoPhopEX](https://github.com/CodyChuGit/ShotoPhopEX). New contributors and agents: start with [`AGENTS.md`](AGENTS.md), then
[`docs/`](docs/) and [`docs/comfy/`](docs/comfy/). If ShotoPhopEX saves you a subscription, a ⭐
helps other people find it.

## 🙏 Credits

- **[ArtCraft](https://github.com/storytold/photocraft) and the PhotoCraft contributors**, full credit.
  The whole editor is theirs: ShotoPhopEX is a branch of PhotoCraft that pulls in every upstream
  release as it ships, so their fixes and features land here too. The generative layer is the only
  part this fork adds.
- **The model teams**, full credit for the weights everything runs on:
  - the **Stable Diffusion** community, whose open ecosystem this all grows from, and
    [ComfyUI](https://github.com/Comfy-Org/ComfyUI), whose folder layout the app reads;
    [Comfy-Org](https://huggingface.co/Comfy-Org) for the repacks most files come from
    ([Krea-2](https://huggingface.co/Comfy-Org/Krea-2),
    [Qwen-Image-2.1](https://huggingface.co/Comfy-Org/Qwen-Image-2.1),
    [Qwen-Image_ComfyUI](https://huggingface.co/Comfy-Org/Qwen-Image_ComfyUI),
    [MOSS-Image](https://huggingface.co/Comfy-Org/MOSS-Image),
    [sam3.1](https://huggingface.co/Comfy-Org/sam3.1));
  - [**Krea**](https://www.krea.ai) for Krea 2;
  - the [**Qwen**](https://huggingface.co/Qwen) team at Alibaba for Qwen-Image, Qwen-Image-Edit and Qwen3-VL;
  - the **MOSS** team ([OpenMOSS-Team](https://huggingface.co/OpenMOSS-Team), with
    [MOSS-Image-SFT](https://huggingface.co/OpenMOSS-Team/MOSS-Image-SFT)) for MOSS-Image, and
    [lodestones](https://huggingface.co/lodestones) for [Kromoss](https://huggingface.co/lodestones/Kromoss)
    and its 8-step DMD2 LoRA;
  - [**Black Forest Labs**](https://huggingface.co/black-forest-labs) for FLUX 3 Image Klein, and
    [mflux](https://github.com/filipstrand/mflux) and [mflux-community](https://huggingface.co/mflux-community)
    for its MLX port and 4-bit files, which our Mac code follows; Apple's [MLX](https://github.com/ml-explore/mlx) team;
  - **Meta** for SAM 3.1, and [hustvl](https://huggingface.co/hustvl) for
    [ViTMatte](https://huggingface.co/hustvl/vitmatte-base-composition-1k).
- **The LoRA and adapter authors:**
  [AusBoss](https://huggingface.co/ausboss) for the
  [Outpaint](https://huggingface.co/ausboss/Qwen-Image-2.1-Outpaint-LoRA),
  [Restore](https://huggingface.co/ausboss/Qwen-Image-2.1-Restore-LoRA) and
  [Klein Outpaint](https://huggingface.co/ausboss/FLUX-3-Image-Klein-Outpaint-LoRA) LoRAs;
  [akhaliq](https://huggingface.co/akhaliq) for the [MOSS 4-step LoRA](https://huggingface.co/akhaliq/MOSS-Image-SFT-4-steps);
  [yijunwang2](https://huggingface.co/yijunwang2) for [Krea 2 AnyPaint](https://huggingface.co/yijunwang2/krea2-anypaint);
  [fal](https://huggingface.co/fal) for the [Multiple Angles LoRA](https://huggingface.co/fal/Qwen-Image-Edit-2511-Multiple-Angles-LoRA);
  [lightx2v](https://huggingface.co/lightx2v) for the [2511 Lightning LoRAs](https://huggingface.co/lightx2v/Qwen-Image-Edit-2511-Lightning);
  [ostris](https://huggingface.co/ostris) for the [Krea 2 style reference](https://huggingface.co/ostris/krea2_turbo_style_reference);
  [chinoll](https://huggingface.co/chinoll) for [Moss-Image-Edit](https://huggingface.co/chinoll/Moss-Image-Edit);
  and [madebyollin](https://huggingface.co/madebyollin) for the tiny preview decoders
  ([TAESD](https://github.com/madebyollin/taesd)).
- **The [Civitai](https://civitai.com) community**, for their kindness and generosity: the workflows, LoRAs and know-how
  shared there (AusBoss's outpaint, restore and inpaint work among them) shaped many of these tools.
- **Our lord and savior Jensen Huang**, for CUDA. 🙏

## License

ShotoPhopEX is dual-licensed under [MIT](LICENSE-MIT) or [Apache-2.0](LICENSE-APACHE), at your
option, like upstream (the native engine's `qir` crate is Apache-2.0 only). The PhotoCraft code
is Copyright (c) 2026 ArtCraft Team and the PhotoCraft contributors; this fork's additions are
Copyright (c) 2026 [Cody Chu](https://github.com/CodyChuGit) and the other ShotoPhopEX
contributors, each in their own contributions.
Required notices are in [NOTICE](NOTICE); bundled fonts, icons and images keep their own
licences, listed in [ATTRIBUTION.md](ATTRIBUTION.md).

**Forking or reusing this code?** You're welcome to, commercially or not, under either licence.
Under MIT, keep the copyright and permission notice; under Apache-2.0, keep the licence, mark the
files you change, and carry over the notices in [NOTICE](NOTICE) that apply to what you
distribute. Third-party parts, the NVIDIA libraries in the release packages and the model weights
have their own terms. Public attribution to ShotoPhopEX by Cody Chu, with a link to
<https://github.com/CodyChuGit/ShotoPhopEX>, is appreciated but is not an additional license
requirement. The compliance notes are in [`docs/compliance/`](docs/compliance/).

Built on [PhotoCraft](https://github.com/storytold/photocraft) by the ArtCraft team. ShotoPhopEX
is an independent fork, not an official PhotoCraft release, and is not made or endorsed by them.
As upstream's [brand licence](https://github.com/storytold/photocraft/blob/main/docs/brand/LICENSE-brand.txt)
asks of forks, it does not include or use the ArtCraft name, wordmark or logos, and since 0.1.2
its installers carry its own name, publisher and install folder. Which parts of this repository
are upstream's and which are the fork's is mapped in [`docs/comfy/ownership.md`](docs/comfy/ownership.md). Thanks to the authors of every open model
and LoRA listed in [Models](#-models).

Model weights are not part of this repository and keep their own licences. Every artwork shown in
the editor screenshots is in the public domain; sources are in
[`docs/images/SOURCES.md`](docs/images/SOURCES.md).

<sub>Adobe, Photoshop and Firefly are trademarks or registered trademarks of Adobe Inc. in the United States and/or other countries. ShotoPhopEX is an independent, open-source project and is not affiliated with, sponsored by or endorsed by Adobe Inc.; these names are used only to describe the workflows it is compatible with. NVIDIA, RTX and CUDA are trademarks of NVIDIA Corporation.</sub>
