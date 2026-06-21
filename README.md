This is the official PyTorch implementation of our paper "Enhancing Scene Text Image Super-Resolution through Visual Feature Decoupling and Semantic Hybrid Alignment"

# Requirements

The code has been tested with the following configuration: 

1. Python 3.10.18
2. torch 1.13.0
3. lmdb 0.8.1
4. cuda 11.6

Install the environment via:

```shell
conda create -n tfdn python==3.10.18
conda activate tfdn
pip install -r requirements.txt
```

## Dataset Preparation

We use the TextZoom dataset for training and evaluation. Download it from this [link](https://drive.google.com/drive/folders/1WRVy-fC_KrembPkaI68uqQ9wyaptibMh) and organize it as follows:

```text
/path/to/textzoom/
  ├── train/
  └── test/
```
Then update `train_data_dir` and `val_data_dir` in `./config.yaml` to point to your dataset paths.


## Text Recognizers
For downstream evaluation, we adopt three popular OCR recognizers:
[CRNN](https://github.com/meijieru/crnn.pytorch)
[MORAN](https://github.com/Canjie-Luo/MORAN_v2)
[ASTER](https://github.com/ayumiymk/aster.pytorch)


## Training and Testing

Default hyperparameters are provided in `config.yaml` and `main.py`. Before running, make sure to:

1. Update dataset paths in config.yaml
2. Download the pretrained PARSeq checkpoint (see below)

### Training
Download the pretrained PARSeq model from [here](https://drive.google.com/file/d/1YKWIErKtdGExDa4WaxSGLNkMFGmNto-m/view?usp=sharing) and place it under the `./model/parseq/` directory. Then execute: 
```
./train.sh
```

### Testing

Download our pretrained TFDN model from [here](https://drive.google.com/file/d/1ngJVw4juxxVnOvbk_1tRmpSL8kRs8AJY/view?usp=sharing) and place it in the checkpoint directory. Then run:
```
./test.sh
```
**NOTE:** You can adjust other hyperparameters (e.g., `n_gpu`, batch size, learning rate) directly in `config.yaml` or `main.py` to suit your hardware setup.
