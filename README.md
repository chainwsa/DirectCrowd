# DirectCrowd: Direct Clean-Target Prediction with Conditional Diffusion for Crowd Density Forecasting

Official code for the paper accepted to [AAAI 2027](https://aaai.org/conference/aaai/aaai-27/).

DirectCrowd predicts 12 future crowd density maps from 8 observed maps. It uses a spatiotemporal encoder to condition a diffusion transformer that predicts clean density maps. A patch-wise count loss helps preserve local crowd counts. Across seven benchmarks, the paper reports about 21% lower average Jensen–Shannon divergence than CrowdMAC.

![Illustration of the DirectCrowd architecture](assets/overview.png)

## Citation

The paper link and BibTeX will be added with the camera-ready version.

## Installation

Install Git LFS to download the dataset annotations and checkpoint. [Git LFS setup](https://docs.github.com/en/repositories/working-with-files/managing-large-files/installing-git-large-file-storage)

```bash
git lfs install
git clone https://github.com/chainwsa/DirectCrowd.git
cd DirectCrowd
git lfs pull
```

Training uses a CUDA-capable NVIDIA GPU with BF16 support. The commands below use Python 3.9 and the CUDA 12.8 wheels. [PyTorch installation options](https://pytorch.org/get-started/previous-versions/)

```bash
conda create -n directcrowd python=3.9 -y
conda activate directcrowd
python -m pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
```

## Datasets

Run `git lfs pull` from the repository root to download the included dataset annotations under [`data/`](data/).

We use the same dataset splits and preprocessing protocol as [CrowdMAC](https://github.com/Fujiry0/CrowdMAC). For inD, please request access through the [official dataset website](https://levelxdata.com/ind-dataset/). Place the prepared inD time splits under `data/ind-time-split/`.

We use all datasets solely for noncommercial research. Each dataset remains subject to its original terms. Rights holders can contact the maintainers about licensing concerns, and we will review the request and remove the affected files where appropriate.

## Training

Train from scratch on the Stanford Drone Dataset (SDD) using the default configuration. We also provide the SDD-pretrained model weights for fine-tuning. [Training configuration](configs/config.yaml) · [Download SDD weights](pretrained/sdd_path.pth)

```bash
python train.py
```

We obtain the reported results on each target dataset by fine-tuning the model from the same SDD-pretrained weights. [Fine-tuning commands](finetune_commands.txt)

## License

DirectCrowd's original source code is available for noncommercial use. [DirectCrowd Noncommercial License](LICENSE)

Parts of this codebase are adapted from CrowdMAC. We thank the authors for their work on crowd density forecasting. [CrowdMAC](https://github.com/Fujiry0/CrowdMAC)

<details>
<summary>CrowdMAC MIT license</summary>

```text
MIT License

Copyright (c) 2024 fujiryo

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

</details>
