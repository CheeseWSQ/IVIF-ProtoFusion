# ProtoFusion

**Learning to Route Modalities with Difference-Aware Prototypes for Multi-modal Image Fusion**

Shiqian Wan, De Cheng, Qiang Ren, Nannan Wang, and Xinbo Gao

ProtoFusion combines explicit cross-modal feature decomposition with prototype-guided selective fusion. It preserves shared scene structures while adaptively integrating informative modality-specific differences. The paper evaluates infrared-visible fusion on MSRS, LLVIP, and M3FD, and medical image fusion on the Harvard Medical dataset.

## Method

![Overview of the ProtoFusion framework](Figure/main.png)

- **Cross-modal Decomposition Encoder (CDE):** extracts shallow and deep representations and separates common information from modality-specific differences using **Similarity-Driven Decomposition (SDD)**.
- **Prototype-Guided Selective Fusion (PGSF):** uses a learnable prototype bank to generate spatial contribution weights for infrared, visible, and complementary features.

[//]: # (- **Difference Mode Regularization &#40;DMR&#41;:** encourages diverse prototypes and confident assignments in high-difference regions during training.)

[//]: # (- **Decoder:** reconstructs the fused image from the fused features.)

CDE is implemented within `ProtoFusion`, rather than as a separate wrapper class. The final model always enables shallow SDD, deep SDD, and PGSF. Its input order is **`model(visible, infrared)`**.

## Results

![Quantitative multi-modal image fusion results](Figure/MMIF.png)

The figure reports the paper's comparisons on MSRS, LLVIP, M3FD, and Harvard Medical. Higher MI, VIF, Q_AB/F, CC, and Q_CB are better; lower Q_CV is better. The paper trains on MSRS and evaluates the other datasets without fine-tuning. These are paper-reported results, not scores automatically produced by the inference script.

## Repository structure

```text
ProtoFusion/
├── Figure/
│   ├── main.png                    # Framework overview
│   └── MMIF.png                    # Quantitative results
├── nets/
│   ├── protofusion.py              # ProtoFusion and PGSF
│   └── protofusion_modules.py      # SDD, encoders, decoder, and basic blocks
├── utils/
│   ├── loss.py                     # Five losses and total objective
│   ├── dataset.py                  # HDF5 training loader
│   ├── dataprocessing.py           # Image-to-patch HDF5 preparation
│   └── img_read_save.py
├── models/
│   └── ProtoFusion.pth             # Checkpoint used by the test script
├── train_protofusion.py
├── test_protofusion.py
└── requirements.txt
```

Run all commands below from the repository root.

## Environment

Create and activate a Conda environment, then install the dependencies:

```bash
conda create -n protofusion python=3.8 -y
conda activate protofusion
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
python -m pip install einops timm h5py numpy opencv-python scikit-image tqdm
```

## Prepare training data

Place the MSRS training images in `MSRS_train/ir/` and `MSRS_train/vi/`. In `utils/dataprocessing.py`, set the input folders to these paths and `data_name` to `MSRS_train`, then generate the HDF5 training file:

```bash
python utils/dataprocessing.py
```

The generated file is saved as `MSRS_train/MSRS_train_imgsize_128_stride_200.h5`.

## Training

Train with the current code defaults on one GPU:

```bash
python train_protofusion.py --gpu 0 --train_h5_path MSRS_train/MSRS_train_imgsize_128_stride_200.h5
```

For two GPUs:

```bash
python train_protofusion.py --gpu 0,1 --train_h5_path MSRS_train/MSRS_train_imgsize_128_stride_200.h5
```

The script uses `DataParallel`. `--shuffle` is an optional flag and is **off by default**; add it to enable shuffled sample order. Available options:

```bash
python train_protofusion.py --help
```

### Logs and checkpoints

Terminal progress includes total loss, the five component losses, and estimated remaining time. The default reporting interval is 10 batches, with an additional report at the end of each epoch.

- Checkpoints: `models/ProtoFusion/` (every 10 epochs and at the end).
- Logs, CSV loss statistics, and run configuration: `logs/ProtoFusion/`.
- Add `--save_latest` to save a latest checkpoint each epoch.
- Change destinations with `--save_dir` and `--log_dir`.

Saved checkpoints contain `epoch`, `model`, `optimizer`, `scheduler`, and `config`. The training entry currently has **no resume CLI option**; retaining optimizer state does not automatically resume a run.

## Testing

### 1. Prepare paired images

Our test data can be downloaded from **Google Drive (https://drive.google.com/file/d/19Bg2ZB0kBMK5vI9MHk1LliLhxihet89C/view?usp=drive_link)**. Extract the data into `test_img/` using the directory structure below.

```text
test_img/
└── MSRS_detect/
    ├── ir/
    │   ├── 00001.png
    │   └── ...
    └── vi/
        ├── 00001.png
        └── ...
```

Corresponding images must have the same filename, including extension, and the same spatial dimensions. The script enumerates every file in `ir/`, so keep non-image files out of that directory. Dataset folder names are configurable; `MSRS_detect` is the current default, not an automatically downloaded dataset.

### 2. Configure the test script

Edit these settings near the top of `test_protofusion.py`:

```python
MODEL_PATH = 'models/ProtoFusion.pth'
SAVE_ROOT = 'test_result_out/ProtoFusion'
DATASET_LIST = ['MSRS_detect']
```

For other prepared datasets, for example:

```python
DATASET_LIST = ['MSRS', 'LLVIP', 'M3FD']
```

Each name must correspond to `test_img/<name>/ir` and `test_img/<name>/vi`. To test a newly trained checkpoint, set `MODEL_PATH` to its file in `models/ProtoFusion/`. If training changed architecture settings, update `build_model()` accordingly; weights are loaded with `strict=True`.

GPU visibility is currently set inside the test script to `0,1,2,3`; edit that line if needed. Testing has no command-line configuration parser.

### 3. Run inference

```bash
python test_protofusion.py
```

Results are saved as PNG images in:

```text
test_result_out/ProtoFusion/<dataset_name>/<image_stem>.png
```

The model fuses grayscale inputs. The test script then combines the fused grayscale image with the visible image's Cr/Cb channels to save a color result. For medical image pairs, place the chosen reference modality in `vi/` and the other in `ir/`, and review whether this color reconstruction is suitable for the intended modality pair. This entry is not a separate medical evaluation protocol.

The test command generates images; it does not automatically calculate the six paper metrics or run downstream object detection. The included evaluator utilities require a separate evaluation setup.

[//]: # (## Paper reference)

[//]: # ()
[//]: # (If you use this work, please cite **Learning to Route Modalities with Difference-Aware Prototypes for Multi-modal Image Fusion**, by Shiqian Wan, De Cheng, Qiang Ren, Nannan Wang, and Xinbo Gao. Publication venue, DOI, and final bibliographic information are not specified here because they have not been confirmed in this repository.)
