

https://github.com/user-attachments/assets/7a1eae17-5a94-49d1-b866-ab30132783ee



https://github.com/user-attachments/assets/3588a28b-e2d1-415c-8aa0-4611bd382f59



https://github.com/user-attachments/assets/e1549a87-6dfb-4ae5-959f-4ddcea7a7591



https://github.com/user-attachments/assets/45a2c453-aee4-43f7-82d1-fcdcd793d867



https://github.com/user-attachments/assets/4b744f8b-25e6-494b-a212-10f2a31bc539



https://github.com/user-attachments/assets/370974ca-a769-47c0-b187-492094011cfe


<div align="center">

<h2>3DE-Agent: Toward Universal Instruction-Driven Agentic 3D Editing</h2>

<p align="center">
  <strong>Liyi Chen</strong><sup>*</sup>,
  <strong>Guowen Zhang</strong><sup>*</sup>,
  <strong>Pengfei Wang</strong>,
  <strong>Zhiyuan Ma</strong>,
  <strong>Yuhui Wu</strong>,
  <strong>Lei Zhang</strong><sup>&dagger;</sup>
  <br>
  <sub>The Hong Kong Polytechnic University &nbsp;&middot;&nbsp; <sup>*</sup>Equal contribution &nbsp;&middot;&nbsp; <sup>&dagger;</sup>Corresponding author</sub>
</p>

<p align="center">
  <a href="https://mt-cly.github.io/3DE-Agent_project_page/"><img src="https://img.shields.io/badge/Project_Page-0f172a?style=flat&logo=googlechrome&logoColor=white" alt="Project Page"></a>
  <a href="https://mt-cly.github.io/3DE-Agent_project_page/traces/"><img src="https://img.shields.io/badge/Interactive_Traces-0d9488?style=flat&logo=diagramsdotnet&logoColor=white" alt="Interactive Traces"></a>
  <a href="https://huggingface.co/mutou0308/3DE-Agent_REFINER"><img src="https://img.shields.io/badge/Refiner_Weights-d97706?style=flat&logo=huggingface&logoColor=white" alt="Refiner Weights"></a>
  <a href="docs/INSTALL.md"><img src="https://img.shields.io/badge/Install_Guide-334155?style=flat&logo=bookstack&logoColor=white" alt="Install Guide"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-16a34a?style=flat&logo=opensourceinitiative&logoColor=white" alt="MIT License"></a>
</p>

<br>

</div>

<table>
  <tr>
    <td align="center" width="50%">
      <video src="https://github.com/user-attachments/assets/4de214bf-0537-43b2-b29c-608c092f26a0" controls width="100%"></video>
      <br><sub><strong>Garden &middot; Dimensional Portal</strong> (Original vs. 3DE-Agent)</sub>
    </td>
    <td align="center" width="50%">
      <video src="https://github.com/user-attachments/assets/0c408f16-1bf2-4f6c-8687-fb228379247d" controls width="100%"></video>
      <br><sub><strong>Horns &middot; Obsidian Lava &amp; Lightning</strong> (Original vs. 3DE-Agent)</sub>
    </td>
  </tr>
  <tr>
    <td align="center" width="50%">
      <video src="https://github.com/user-attachments/assets/d64d52c8-105e-4f47-8e48-e42b285afdd4" controls width="100%"></video>
      <br><sub><strong>Kitchen &middot; Voxel Dimensional Rift</strong> (Original vs. 3DE-Agent)</sub>
    </td>
    <td align="center" width="50%">
      <video src="https://github.com/user-attachments/assets/e62fbbd5-5361-42e4-b1de-5ad65f50461a" controls width="100%"></video>
      <br><sub><strong>Bicycle &middot; Storm &amp; Lightning</strong> (Original vs. 3DE-Agent)</sub>
    </td>
  </tr>
  <tr>
    <td align="center" width="50%">
      <video src="https://github.com/user-attachments/assets/d21cb3dd-bfac-43f0-aad7-d5caf103c5c9" controls width="100%"></video>
      <br><sub><strong>Bear &middot; Shattering into Petals</strong> (Original vs. 3DE-Agent)</sub>
    </td>
    <td align="center" width="50%">
      <video src="https://github.com/user-attachments/assets/0da90509-c657-4085-98a4-af8690b749b4" controls width="100%"></video>
      <br><sub><strong>Waymo AD &middot; Nighttime Relighting</strong> (Original vs. 3DE-Agent)</sub>
    </td>
  </tr>
</table>

---

## Overview

**3DE-Agent** is a **self-improving (SI)** agentic framework for universal, instruction-driven 3D Gaussian Splatting (3DGS) editing. Through closed-loop self-improvement, 3DE-Agent progressively evolves reusable, contract-verified 3DGS editing tools and pairs them with a Multi-View Diffusion Refiner to handle diverse, open-ended editing instructions across indoor, outdoor, and autonomous-driving scenes.

This inference release includes:
- **Self-Improved Reusable 3DGS Tool Library (`library/`)**: Contract-verified tool library spanning 3D localization, preservation-aware removal, asset generation & contact grounding, direct Gaussian deformation, and multi-view appearance/relighting.
- **End-to-End Multi-View Diffusion Refiner (`refiner/` + `repair_views`)**: Repairs occluded holes, shadows, and multi-view artifacts via OPSD generative refinement followed by warm-start local 3DGS fine-tuning (freezing untouched Gaussians byte-for-byte).
- **Agentic Inference Controller**: Sandboxed `bubblewrap` execution engine with visual multi-view & held-out verification before final delivery.
- **Interactive Trace Viewer (`visualize_trace.py`)**: Exports any local run into a self-contained offline HTML reasoning timeline.

<p align="center">
  <img src="assets/method.webp" width="96%" alt="3DE-Agent Framework Overview" />
</p>

---

## Installation

> [!NOTE]
> **Requirements**: Linux + NVIDIA GPU (**24 GB+ VRAM** recommended; verified on H20 / A100 / RTX 4090) with `bubblewrap` and `ffmpeg` (`sudo apt-get install -y bubblewrap ffmpeg`).

### 1. Core Controller Environment
```bash
git clone https://github.com/PolyU-VCLab/3DE-Agent.git
cd 3DE-Agent
conda create -n 3de-agent python=3.10 -y
conda activate 3de-agent
pip install -e .
```

### 2. Specialized 3D Backends
3DE-Agent dispatches specialized 3D models inside isolated Conda environments (see [`docs/INSTALL.md`](docs/INSTALL.md) for complete setup instructions):

| Backend | Config Keys | Source |
| :--- | :--- | :--- |
| **3D Gaussian Splatting** | `gaussian_python`, `gaussian_repo` | [graphdeco-inria/gaussian-splatting](https://github.com/graphdeco-inria/gaussian-splatting) |
| **Depth Anything 3** | `depth_python`, `depth_repo` | [ByteDance-Seed/Depth-Anything-3](https://github.com/ByteDance-Seed/Depth-Anything-3) |
| **SAM 3** | `sam_python`, `sam_model` | `facebook/sam3` |
| **TRELLIS.2** | `trellis_python`, `trellis_repo` | [microsoft/TRELLIS](https://github.com/microsoft/TRELLIS) |
| **Multi-View Refiner** | `opsd_python`, `./refiner` | `pip install -r refiner/requirements.txt` |

### 3. Download Multi-View Refiner Checkpoints
Download both `3DE-Agent_REFINER.ckpt` (~9.7 GB) and `sdxl_vae.safetensors` (~335 MB) from Hugging Face into `./weights/` in one command:
```bash
mkdir -p weights
huggingface-cli download mutou0308/3DE-Agent_REFINER --local-dir ./weights
```

### 4. Configure Local Paths & API Credentials
```bash
cp config.example.json config.local.json
# Fill in your local Python paths, third-party repo paths, and ./weights/ paths

export OPENAI_API_KEY="your-api-key"
# Optional: export OPENAI_BASE_URL="https://your-openai-compatible-endpoint"
```

> [!TIP]
> `config.local.json` is ignored by Git so local paths and API credentials are never committed.

---

## Quick Start

**1. Edit any 3DGS scene** (standard directory containing `cameras.json` and `point_cloud/iteration_*/point_cloud.ply`):
```bash
python edit.py \
  --scene /path/to/kitchen/gaussian \
  --instruction "Remove the yellow LEGO excavator from the table and place a detailed miniature antique-bronze Eiffel Tower souvenir standing upright on the tabletop in its place." \
  --output ./outputs/kitchen_eiffel \
  --config config.local.json \
  --scene-name kitchen \
  --gpu 0
```
Outputs `result.json` (delivered 3DGS model path) and `events.jsonl` (structured execution trace) under `--output`.

**2. Export an interactive offline HTML reasoning trace:**
```bash
python visualize_trace.py \
  --run ./outputs/kitchen_eiffel \
  --out ./outputs/kitchen_eiffel/trace.html
```
We provide several detailed step-by-step execution examples showcasing complete tool calls and visual verification logs: <a href="https://mt-cly.github.io/3DE-Agent_project_page/traces/"><img src="https://img.shields.io/badge/Interactive_Traces-0f172a?style=flat&logo=diagramsdotnet&logoColor=white" alt="Interactive Traces" align="absmiddle"></a>

**3. Verify installation:**
```bash
pytest -q
```

<details>
<summary><strong>More Reproducible CLI Examples</strong></summary>

```bash
# Horns Obsidian Lava Triceratops
python edit.py \
  --scene /path/to/horns/gaussians \
  --instruction "Transform the triceratops skull into dark volcanic obsidian with glowing molten orange-red lava cracks flowing along its bone fissures, ignite intense realistic glowing orange flames inside its hollow eye sockets, and arc bright crackling golden-orange energy lightning between the tips of its two large forward horns. Dim the surrounding museum hall into dramatic warm moody spotlighting (ensure photorealistic volumetric lighting and textures, avoiding flat or cartoonish stickers)." \
  --output ./outputs/horns_obsidian_lava --config config.local.json --scene-name horns --gpu 0

# Waymo Autonomous Driving Nighttime Relighting
python edit.py \
  --scene /path/to/waymo_sf_hill_stop/gaussian \
  --instruction "Transform the daytime San Francisco hillside STOP intersection into a dark nighttime driving scene with glowing warm streetlamps, illuminated house windows, and bright ego-car headlight beams illuminating the road ahead." \
  --output ./outputs/waymo_night --config config.local.json --scene-name waymo_sf_hill_stop --gpu 0

# Bear Hexagonal See-Through Windows
python edit.py \
  --scene /path/to/bear/gaussian \
  --instruction "Interleave the solid granite bear with scattered crisp hexagonal see-through windows revealing the reconstructed 3D trees and garden path directly behind it." \
  --output ./outputs/bear_hex --config config.local.json --scene-name bear --gpu 0
```

</details>

---

## Repository Structure

```text
3DE-Agent/
├── edit.py                  # One-command 3DGS editing CLI
├── visualize_trace.py       # Export any run into a self-contained interactive HTML trace
├── config.example.json      # Portable runtime configuration template
├── assets/                  # Animated 3D visual showcase & framework overview figure
├── rsi/                     # Agentic inference engine & bubblewrap sandbox
├── library/                 # Self-improved reusable 3DGS editing tools + JSON contracts
├── refiner/                 # Multi-View Diffusion Refiner module (configs/inference.yaml)
├── docs/INSTALL.md          # Detailed backend environment & checkpoint setup guide
└── tests/                   # Inference unit & release sanity tests (20/20 passing)
```

---

## Citation

If you find **3DE-Agent** useful in your research, please consider citing:

```bibtex
@article{chen20263deagent,
  title   = {3DE-Agent: Toward Universal Instruction-Driven Agentic 3D Editing},
  author  = {Chen, Liyi and Zhang, Guowen and Wang, Pengfei and Ma, Zhiyuan and Wu, Yuhui and Zhang, Lei},
  journal = {arXiv preprint},
  year    = {2026}
}
```

## License

This repository is released under the [MIT License](LICENSE).
