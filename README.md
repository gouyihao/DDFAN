# Dual-domain Fusion Attention Network for Remote Sensing Image Dehazing

> **Abstract:** 
In remote sensing image processing, haze significantly reduces image clarity, thereby severely impacting subsequent image processing and analysis tasks. Convolutional Neural Network (CNN) based dehazing models can effectively remove haze from remote sensing images, thereby enhancing their clarity. However, existing dehazing methods based on CNN have limitations in handling global dependencies. When training deep networks, gradient signals may gradually diminish or even vanish. To address the aforementioned challenges, this paper proposes a novel Dual-domain Fusion Attention Network (DDFAN) based on the concept of frequency-spatial dual guidance, leveraging the strengths of Transformers in capturing global relationships. DDFAN incorporates a new Spatial and Channel Fusion Attention (SCFA), complemented by a Multi-Dconv Head Transposed Attention Expanded by Taylor Formula (T-MDTA). This combined approach enables DDFAN to recover finer details from hazy images. Experimental results on the remote sensing StateHaze1k dataset demonstrate that the proposed method achieves significant improvements in dehazing performance metrics, with an average increase of 1.2888dB in Peak Signal-to-Noise Ratio (PSNR) and 0.0139 in Structural Similarity Index Measure (SSIM), representing an improvement of approximately 1.5\% over the baseline and outperforming existing methods.

## Preparation

### Install

We conduct all the experiments on Python 3.8 + PyTorch 2.4.1 + CUDA 12.1

1. Clone our repository
```
git clone https://github.com/qiushiyin/DDFAN.git
cd DDFAN
```

2. Make conda environment
```
conda create -n ddfan python=3.8
conda activate ddfan
```

3. Install dependencies
```
conda install pytorch=2.4.1 torchvision torchaudio cudatoolkit=12.1 -c pytorch
pip install -r requirements.txt
```

### Download

All the pretrained models can be obtained on [BaiduPan]

The final file path should be the same as the following:

```
┬─ datasets
│   ├─ Haze1k
    │   ├─ train
    │   │   ├─ target
    │   │   │   └─ ... (clear images)
    │   │   └─ input
    │   │       └─ ... (hazy images)
    │   └─ test_moderate
    │       └─ ...
    │   └─ test_thin
    │       └─ ...
    │   └─ test_thick
    │       └─ ...
└─ Dehazing
    ├─ DDFAN
    │   ├─ options
    │   │   ├─ train
    │   │   │   └─ ... (yamls of training)
    │   │   └─ test
    │   │       └─ ... (yamls of testing)
    │   ├─ experiments
    │   |   └─ ... (pth of training)
    │   └─ results
    │       └─ ... (pictures of testing)
```

## Training and Testing

### Train

Training settings can be modified in `options\train\DDFAN.yml`.
Test scripts can be found and modified in `train.sh`.
Then run the following script to train the model:

```sh
sh train.py
```

### Test

Training settings can be modified in `options\test\DDFAN.yml`.
Test scripts can be found and modified in `test.sh`.
Run the following script to test the trained model:

```sh
sh test.sh
```

## Citation
```
@ARTICLE{,
  author={},
  journal={}, 
  title={Dual-domain Fusion Attention Network for Remote Sensing Image Dehazing}, 
  year={},
  volume={},
  number={},
  pages={},
  keywords={},
  doi={}}
```