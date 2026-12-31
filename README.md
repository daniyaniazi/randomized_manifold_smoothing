<div align="center">

# Randomized Manifold Smoothing for Formal Robustness to Semantic Perturbations

**ICLR 2027**

[Daniya Niazi](https://github.com/daniyaniazi)<sup>1</sup> ·
[Alaa Anani](https://alaaanani.github.io/)<sup>2,3</sup> ·
[Bernt Schiele](https://www.mpi-inf.mpg.de/departments/computer-vision-and-machine-learning/people/bernt-schiele)<sup>2</sup> ·
[Jonas Fischer](https://explainablemachines.com/team/)<sup>2</sup>

<sup>1</sup> Saarland University &nbsp;&nbsp;
<sup>2</sup> Max Planck Institute for Informatics &nbsp;&nbsp;
<sup>3</sup> CISPA Helmholtz Center for Information Security

[![arXiv](https://img.shields.io/badge/arXiv-2611.36126-b31b1b.svg)](https://arxiv.org/abs/2611.36126)
[![OpenReview](https://img.shields.io/badge/OpenReview-Paper-8c1b13.svg)](https://openreview.net/forum?id=junLsbcJhV)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

</div>

<!-- Overview figure placeholder: add docs/images/overview.png and uncomment below.
<p align="center"><img src="docs/images/overview.png" alt="Overview of randomized manifold smoothing" width="95%"></p>
-->

**TL;DR.** Randomized manifold smoothing (RMS) adapts Gaussian perturbations to the local geometry around each input. Instead of adding noise equally in every direction, RMS finds nearby examples, fits local PCA, and shapes noise along the resulting directions. This repository provides experiments for image classification, semantic segmentation, distribution shifts, and CLIP image–text retrieval.

## Contents

- [Method and results](#method-and-results)
- [Installation](#installation)
- [Dataset setup](#dataset-setup)
- [Configuration](#configuration)
- [Build an index](#build-an-index)
- [Run isotropic smoothing](#run-isotropic-smoothing)
- [Run manifold smoothing](#run-manifold-smoothing)
- [Run segmentation certification](#run-segmentation-certification)
- [Results and visualizations](#results-and-visualizations)
- [Additional experiments](#additional-experiments)
- [Citation](#citation)

## Method and results

For an input \(x\), RMS retrieves \(k\) neighbors from a reference index and fits PCA to the neighborhood. If \(V\) contains the retained directions and \(\lambda\) their eigenvalues, the implementation adds a perturbation of the form \(V\operatorname{diag}(\sqrt{\lambda})z\) to the original input, with Gaussian \(z\). Isotropic smoothing instead adds Gaussian noise directly in all coordinates. The local basis is held fixed while sampling an input's noisy predictions.

For classification, independent pilot and estimation samples select a class and estimate a confidence bound. The method abstains when it cannot certify a majority. The classification and segmentation experiments compare noise applied to the same fixed base models.

<p align="center"><img src="docs/images/celeba_neighbours_and_noise.png" alt="A CelebA image and its neighbors, followed by manifold and isotropic perturbations" width="100%"></p>
<p align="center"><em>Top: an input and example nearest neighbors. Middle: PCA-shaped samples. Bottom: isotropic samples. The saved visualization uses σ = 0.5.</em></p>

<p align="center"><img src="docs/images/certified_accuracy.png" alt="Certified accuracy versus noise scale for CelebA, CelebA-HQ, and CelebAMask-HQ" width="100%"></p>
<p align="center"><em>Saved single-run results: classification certified accuracy on CelebA and CelebA-HQ, and certified pixel accuracy on CelebAMask-HQ. Each displayed run evaluated 100 images. This figure uses the existing result files and is not a five-seed aggregate.</em></p>

The two certificate geometries differ: isotropic smoothing uses an ambient-space ball, while PCA-shaped noise produces a region described in the retained local coordinates. Interpret radii and volumes with their corresponding geometry rather than comparing their raw values as if they were the same norm.

## Installation

The experiments use Python, PyTorch, NumPy, scikit-learn and Annoy. Install a PyTorch build suitable for your CPU or CUDA environment, then install the project dependencies:

```bash
git clone https://github.com/daniyaniazi/randomized_manifold_smoothing.git
cd randomized_manifold_smoothing
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Experiments can be computationally expensive, especially PCA on high-resolution images. GPU availability, memory, `knn_k`, resolution, number of test images, and Monte Carlo samples all affect runtime. CLIP requires an additional installation described [below](#clip-and-rococo-retrieval).

## Dataset setup

Download the datasets separately and follow their respective access and usage terms. The repository does not include the image datasets or trained checkpoints.

| Experiment | Data and model | Relevant configurations |
| --- | --- | --- |
| Smile classification | [CelebA](https://mmlab.ie.cuhk.edu.hk/projects/CelebA.html) images and attributes; ResNet-18 | `src/configs/training/smile_resnet_celeba.yaml`, `src/configs/experiments/certify_celeba_*.yaml` |
| Smile classification, high resolution | CelebA-HQ images and a matching CelebA-HQ attribute file; ResNet-18 | `src/configs/training/smile_resnet_celebahq.yaml`, `src/configs/experiments/certify_celebahq_*.yaml` |
| Face segmentation | [CelebAMask-HQ](https://github.com/switchablenorms/CelebAMask-HQ) images and masks; pretrained BiSeNet | `src/configs/experiments/certify_celebahq_seg_*.yaml` |
| Image–text retrieval | COCO images and [RoCOCO](https://github.com/pseulki/rococo) annotations; CLIP ViT-B/32 | `src/configs/experiments/rococo_clip_*.yaml` |

Edit `dataset.root_dir`, `dataset.image_dir`, `dataset.annotation_file`, `dataset.mask_dir`, and `model.checkpoint_path` where applicable. CelebA-HQ uses its own matching attribute file; update its absolute path as well. **The paths supplied in the YAML files point to the original computing environment and must be changed.** Keep dataset paths, image preprocessing, image size and split seed consistent across training, indexing and certification.

Train a CelebA smile classifier, or set `model.checkpoint_path` to an existing compatible checkpoint:

```bash
python -m src.experiments.training.resnet_smile.main \
  --config src/configs/training/smile_resnet_celeba.yaml
```

For CelebA-HQ, use `src/configs/training/smile_resnet_celebahq.yaml`. For segmentation, provide the compatible pretrained checkpoint at the configured path; the experiment uses the BiSeNet face-parsing model with 19 classes.

## Configuration

Configurations are under `src/configs/experiments/`. The classification pixel configs for CelebA and CelebA-HQ set `knn_k: 500`, `n0_samples: 30`, `n_samples: 100` and `alpha_conf: 0.001`; the segmentation example uses `n0_samples: 10`, `n_samples: 100`, `tau: 0.75`, and `alpha_conf: 0.001`. Check the selected file rather than assuming these values apply to every experiment.

### Local PCA and noise

| Setting | Meaning |
| --- | --- |
| `smoothing.mode` | `pixel` or `latent` for image classification. |
| `smoothing.use_manifold` | `true` for PCA-shaped noise; `false` for ambient isotropic noise. |
| `smoothing.knn_k` | Number of neighbors used to estimate local PCA. |
| `smoothing.pca_dim` | Optional retained component count in the classification pipeline. `null` retains `min(k, input dimension)`; an explicit value must respect the centered-neighborhood rank, at most `k - 1`. |
| `smoothing.eps_eig` | Minimum eigenvalue used to stabilize PCA noise. |
| `smoothing.scale_noise` | If `false`, the Gaussian standard deviation in PCA coordinates is `sigma`. If `true`, it is `sigma / sqrt(lambda_max)`. |
| `index.backend`, `index.metric`, `index.n_trees` | Neighbor-index backend, distance and Annoy tree count. Use the same settings when building and loading an index. |

The segmentation configuration currently uses the PCA behavior supported by its own schema; do not assume every classification-specific option is available there. `pca_dim: null` preserves the implementation's existing default, including its floored near-zero component when applicable.

### Certification and output

| Setting | Meaning |
| --- | --- |
| `smoothing.sigma` / `sigma_values` | Noise scale or sweep. `--sigmas` overrides the configured list. |
| `smoothing.n0_samples` | Pilot samples for selecting the candidate class. |
| `smoothing.n_samples` | Monte Carlo samples for the confidence estimate or segmentation test. |
| `alpha_conf` | Confidence error probability for classification; family-wise error level for segmentation. |
| `smoothing.tau` | Segmentation probability threshold used in per-pixel testing. |
| `dataset.subset_size`, `seed`, `dataset.split_seed` | Evaluation size and seeds. Set the intended subset and keep the split consistent across stages. |
| `output.output_dir`, `save_per_sample`, `save_visualizations` | Destination and optional artifacts. |

The YAML examples use small evaluation subsets. Set the sample counts, sigmas, subset and seeds to match the experiment you want to reproduce.

## Build an index

Manifold smoothing needs a reference index in the same representation and preprocessing space as the query. To build the CelebA pixel index from the configured training split:

```bash
python -m src.experiments.indexing.celeba_images \
  --config src/configs/experiments/certify_celeba_pixel.yaml --space pixel
```

For CelebA-HQ, use `certify_celebahq_pixel.yaml`. For latent-space experiments, configure the VAE and use the appropriate latent YAML with `--space latent`. The certification code can also build a missing index where configured. Index generation for segmentation and CLIP is shown in their respective sections.

## Run isotropic smoothing

```bash
# CelebA
python -m src.experiments.certify.celeba \
  --config src/configs/experiments/certify_celeba_isotropic_pixel.yaml --sigmas 0.1 0.5 1.0

# CelebA-HQ
python -m src.experiments.certify.celeba \
  --config src/configs/experiments/certify_celebahq_isotropic_pixel.yaml --sigmas 0.1 0.5 1.0
```

## Run manifold smoothing

```bash
# CelebA
python -m src.experiments.certify.celeba \
  --config src/configs/experiments/certify_celeba_pixel.yaml --sigmas 0.1 0.5 1.0

# CelebA-HQ
python -m src.experiments.certify.celeba \
  --config src/configs/experiments/certify_celebahq_pixel.yaml --sigmas 0.1 0.5 1.0
```

The CLI accepts one or multiple values after `--sigmas`. Omitting the flag uses `sigma_values` from the configuration when present. Match the classifier checkpoint and index to the dataset and input resolution in the chosen configuration.

## Run segmentation certification

Set the CelebAMask-HQ paths and BiSeNet checkpoint in both segmentation YAML files. Build a pixel index for manifold smoothing, then run each mode:

```bash
python -m src.experiments.indexing.celebahq_seg_images \
  --config src/configs/experiments/certify_celebahq_seg_manifold.yaml

python -m src.experiments.certify.celebahq_segmentation \
  --config src/configs/experiments/certify_celebahq_seg_isotropic.yaml --sigmas 0.1 0.5 1.0

python -m src.experiments.certify.celebahq_segmentation \
  --config src/configs/experiments/certify_celebahq_seg_manifold.yaml --sigmas 0.1 0.5 1.0
```

Segmentation uses per-pixel tests with Holm correction. Reported certified pixel accuracy counts pixels that are both correct and certified, divided by all pixels; abstentions therefore count against the score.

## Results and visualizations

Classification runs write under `output/smile_classification/<dataset>/certify/<mode>/sigma_<value>/`; segmentation runs use `output/segmentation/celebamaskhq/certify/<mode>/sigma_<value>/`. OOD runs use separate directories. Depending on the output settings, each run includes:

- `metrics.json`: aggregate accuracy, abstention, radius and other run statistics.
- `results.csv`: per-image predictions and certificate details.
- `visualizations/`: selected examples, perturbations and summary figures.
- PCA eigenvalue and geometry artifacts when enabled by the selected configuration.

Classification `certified_accuracy` is the fraction of evaluated examples that are correct and non-abstained. Radius statistics use non-abstained examples. Segmentation reports pixel accuracy, certified pixel accuracy, mIoU, certified mIoU and abstention. The classification accuracy plotted above is not a certified-accuracy-versus-radius curve.

To regenerate the three-panel README figure from compatible saved runs:

```bash
python scripts/plot_readme_results.py --output-root output
```

The script reads each mode's `sigma_*/metrics.json` files. The checked-in plot shows the existing single-run outputs; newly generated values can differ with data, checkpoints, seeds and code version. The qualitative image above is a saved CelebA visualization. Replace either file in `docs/images/` with an updated figure when desired.

## Additional experiments

### OOD evaluation with non-OOD references

To evaluate an attribute shift such as `Wearing_Hat`, train a classifier excluding attribute-positive examples and build a separate reference index containing only attribute-negative training images. Set matching dataset paths and split seeds in the training and certification configurations first:

```bash
python -m src.experiments.training.resnet_smile.main \
  --config src/configs/training/smile_resnet_celeba.yaml --ood_attr Wearing_Hat
python -m src.experiments.indexing.celeba_non_ood \
  --config src/configs/experiments/celeba/non_ood_index.yaml --attribute Wearing_Hat
python -m src.experiments.certify.celeba \
  --config output/smile_classification/celeba/index/non_ood/wearing_hat/pixel/annoy/euclidean/certify.yaml \
  --sigmas 0.1 0.5
```

The builder creates the last configuration with its reference-index path. Certification validates index provenance and row ordering. The filtered-reference workflow currently supports CelebA pixel space with Annoy and Euclidean distance. Its query pool is selected separately from its reference pool.

### Projected and matched-norm baselines

The PCA-subspace isotropic baseline uses equal noise variance along retained PCA directions. The matched-norm projected and ambient baselines match expected squared perturbation norm to unscaled manifold noise. Their configurations use `scale_noise: false` and separate result directories:

```bash
python -m src.experiments.certify.celeba --config src/configs/experiments/certify_celeba_projected_iso.yaml --sigmas 0.5
python -m src.experiments.certify.celeba --config src/configs/experiments/certify_celeba_matched_norm_projected.yaml --sigmas 0.5
python -m src.experiments.certify.celeba --config src/configs/experiments/certify_celeba_matched_norm_ambient.yaml --sigmas 0.5
```

### CLIP and RoCOCO retrieval

Install [OpenAI CLIP](https://github.com/openai/CLIP), prepare COCO images and the RoCOCO annotation files, and update `image_dir`, `annotation_dir`, `embedding_cache_dir` and `index_dir` consistently in the three RoCOCO configs:

```bash
python -m pip install git+https://github.com/openai/CLIP.git

# Cache normalized image and caption embeddings, then index image embeddings.
python -m src.experiments.clip_embedding.generate_embeddings \
  --config src/configs/experiments/rococo_clip_baseline.yaml
python -m src.experiments.indexing.rococo_clip_images \
  --config src/configs/experiments/rococo_clip_manifold.yaml

# Evaluate a caption bank. Remove --ann-file to evaluate all configured banks.
python -m src.experiments.eval.rococo_clip_eval --config src/configs/experiments/rococo_clip_baseline.yaml --ann-file danger.json
python -m src.experiments.eval.rococo_clip_eval --config src/configs/experiments/rococo_clip_isotropic.yaml --ann-file danger.json --sigma 0.1
python -m src.experiments.eval.rococo_clip_eval --config src/configs/experiments/rococo_clip_manifold.yaml --ann-file danger.json --sigma 0.1
```

The RoCOCO entry point evaluates retrieval under smoothed CLIP embeddings and reports Recall@1/5/10 and adversarial-caption rank statistics. This retrieval evaluation is distinct from the classification and segmentation statistical certification routines.

## Citation

```bibtex
@article{niazi2026randomized,
  title   = {Randomized Manifold Smoothing for Formal Robustness to Semantic Perturbations},
  author  = {Niazi, Daniya and Anani, Alaa and Schiele, Bernt and Fischer, Jonas},
  journal = {arXiv preprint arXiv:2611.36126},
  year    = {2026},
  url     = {https://arxiv.org/abs/2611.36126}
}
```

## License

Code is released under the [MIT License](LICENSE). Datasets and third-party models have their own terms.
