# Environment & Dependency Setup

3DE-Agent orchestrates specialized 3D foundation models inside isolated per-environment Python runtimes.

## 1. Core Controller Environment
```bash
conda create -n 3de-agent python=3.10 -y
conda activate 3de-agent
pip install -e .
```
Make sure Linux `bubblewrap` (`bwrap`) is installed for sandboxed tool execution (`sudo apt-get install bubblewrap`).

## 2. Sub-Environments & Third-Party Repositories
Install each external 3D backend according to its official repository and record the Python binary & repo path in `config.local.json`:
- **3D Gaussian Splatting** (`gaussian_python`, `gaussian_repo`): https://github.com/graphdeco-inria/gaussian-splatting
- **Depth Anything 3** (`depth_python`, `depth_repo`): https://github.com/ByteDance-Seed/Depth-Anything-3
- **SAM 3** (`sam_python`, `sam_model`): `facebook/sam3`
- **TRELLIS.2** (`trellis_python`, `trellis_repo`): https://github.com/microsoft/TRELLIS
- **Multi-View Refiner** (`opsd_python`, `./refiner`): install `pip install -r refiner/requirements.txt` in your PyTorch + xFormers environment.

## 3. Refiner Checkpoint Download
Download both the pre-trained Multi-View Refiner checkpoint (`3DE-Agent_REFINER.ckpt`, ~9.7 GB) and SDXL VAE (`sdxl_vae.safetensors`, ~335 MB) in one command:
```bash
mkdir -p weights
huggingface-cli download mutou0308/3DE-Agent_REFINER --local-dir ./weights
```
Update `resources.opsd_checkpoint` and `resources.opsd_vae_checkpoint` in `config.local.json`.
