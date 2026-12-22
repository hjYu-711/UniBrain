# Uni-Brain: Anatomy-Informed Diffusion for Multi-Tracer Synthesis and Counterfactual Prognosis from Cross-Sectional Data

## 1. Project Introduction

This project implements the core methodology of the paper **"Uni-Brain: Anatomy-Informed Diffusion for Multi-Tracer Synthesis and Counterfactual Prognosis from Cross-Sectional Data."** The framework is designed to utilize **cross-sectional data** to simultaneously achieve:

* **Multi-tracer PET Synthesis**: Generating 3D PET volumes for target tracers using T1w-MRI as the structural context.
* **Counterfactual Prognosis**: Predicting longitudinal PET follow-ups under controllable clinical conditions, even in the absence of paired longitudinal scans.

---

## 2. Methodology Overview (Architecture)

Uni-Brain consists of two primary stages:

1. **Shared MRI–PET Latent Space (VAE)**
* Encodes MRI and PET into a unified latent space.
* The decoder reconstructs the corresponding modality's volumetric data.
* Provides a low-dimensional, structurally consistent latent representation for the subsequent diffusion model.


2. **Conditional Latent Diffusion Model (LDM / Diffusion UNet)**
* Performs diffusion generation within the latent space.
* **Conditions included**:
* **Anatomy-informed spatial conditioning**: Injects MRI latents as spatial constraints to maintain anatomical fidelity and suppress structural drift.
* **Hybrid clinical conditioning**: Disentangles continuous variables (e.g., age, cognitive scores) and discrete attributes (e.g., sex, APOE status) for smooth, interpretable "progression/counterfactual" generation.





---

## 3. Data Preparation (`datasets/` Directory & `.npy` Files)

Data indexing is managed via **three `.npy` files** located in the `datasets/` directory. Each `.npy` file stores a **Python list** where each element is a **dictionary (entry)** describing a single sample or a longitudinal subject with multiple timepoints.

> Place the following files in the `datasets/` folder. Ensure filenames match those defined in your `dataset.py`:
> * `datasets/train.npy`
> * `datasets/val.npy`
> * `datasets/test.npy`
> 
> 

### 3.1 `.npy` Entry Format Examples

Your dictionary entries likely follow this format:

An element in the `.npy` list may represent a sequence of sessions for a single subject:

```python
{
  "has_T1w": ["ses-M000", "ses-M060"],
  "has_T1w_other": ["ses-M000"],
  "ses-M000": {
      "study": "ADNI1",
      "subject_id": "sub-ADNI037S0467",
      "session_id": "ses-M000",
      "Sex": "F",
      "Abeta": "500.5",
      "Tau": "249.9",
      "PTau": "23.98",
      "a_stat": "None",
      "tau_stat": "None",
      "Diagnosis": "CN",
      "T1w": T1w_path,
      "FDG": FDG_path,
      "AV45": AV45_path,
      "AV1451": AV1451_path
    },
  "ses-M060": {
      "study": "ADNI2",
      "subject_id": "sub-ADNI037S0467",
      "session_id": "ses-M060",
      "Sex": "F",
      "Abeta": "444.1",
      "Tau": "241.2",
      "PTau": "23.38",
      "a_stat": "None",
      "tau_stat": "None",
      "Diagnosis": "MCI",
      "T1w": T1w_path,
      "FDG": FDG_path,
      "AV45": AV45_path,
      "AV1451": AV1451_path
    }
}

```

### 3.2 Missing Value Convention

Missing values are represented as the string `"None"`. These are typically converted to `np.nan` or handled via masking within `dataset.py`. Maintain this string format to ensure compatibility.

---

## 4. Training Pipeline

Training is executed in two steps:

### 4.1 Step 1: VAE (AutoEncoder) Training

**Goal**: Learn a shared latent representation for MRI/PET and ensure high-quality reconstruction.

* **Output**: VAE checkpoint (e.g., `checkpoint_vae.pth`).
* **Command**: Usually `python train_vae.py`.

### 4.2 Step 2: LDM / Diffusion UNet (Pure-LDM) Training

**Goal**: Model conditional diffusion within the VAE latent space.

* **Inputs**: MRI latent (spatial/anatomy condition) + Clinical variables (hybrid condition).
* **Dependencies**: A pre-trained VAE checkpoint.
* **Output**: UNet checkpoint (e.g., `checkpoint_unet.pth`).

---

## 5. Inference and Evaluation

During testing, the model evaluates subjects individually and saves generated outputs to:

* `./results/LDM/longitudinal_prediction/samples`


---

## 6. Directory Structure (Recommended)

```text
.
├─ datasets/
│  ├─ train.npy
│  ├─ val.npy
│  └─ test.npy
├─ results/
│  ├─ AutoEncoder/
│  └─ LDM/
├─ (Training/Testing scripts and configs...)
└─ README.md

```

