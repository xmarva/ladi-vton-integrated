# ladi-vton-integrated

Virtual try-on for your own photos. Give it a photo of a person and a photo of a garment, and get back the person wearing that garment.

![Four try-ons in columns: the person, the garment and the result](docs/examples.jpg)

*Results from a Kaggle T4. Photos from [VITON-HD](https://github.com/shadow2496/VITON-HD), see [Licences](#licences).*

The try-on itself is done by [LaDI-VTON](https://github.com/miccunifi/ladi-vton), but it needs the person's pose and segmentation, which only come with ready-made datasets. Here OpenPose and SCHP compute them, and `tryon.py` ties everything together in one command.

> **Status.** The whole path from photos to result has been tested with the real weights on Kaggle (Tesla T4), in the mode without Docker. Try-on has not yet been run on Colab or inside the Docker images on an NVIDIA GPU.

## Quick start

```bash
git clone https://github.com/xmarva/ladi-vton-integrated
```

```bash
cd ladi-vton-integrated
```

```bash
python3 tryon.py --person me.jpg --garment tshirt.jpg --category upper_body
```

The result is `results/me__tshirt.png`, up to 384×512 pixels, with the proportions of the original photo.

You don't need the submodules (their repositories are currently unavailable): all the code is already in the Docker images.

## Kaggle and Google Colab

If you don't have a GPU, open [`tryon.ipynb`](tryon.ipynb) in Kaggle or Colab. Turn on the GPU (on Kaggle, Internet as well) and run the cells in order. The notebook first runs on ready-made examples, then you can put in your own photos.

The first run on Kaggle takes 5–10 minutes, while the environments are created and the weights are downloaded. After that, one image takes about 7 seconds on a T4, plus about a minute to load the models on every run.

## Without Docker

The notebook uses the `--no-docker` mode. It is also meant for your own Linux machine with an NVIDIA GPU, but has only been tested on Kaggle. It needs [uv](https://docs.astral.sh/uv/):

```bash
pip install uv
```

```bash
python3 tryon.py --no-docker ~/tryon-env --person me.jpg --garment tshirt.jpg --category upper_body
```

The script creates three Python environments in the given folder, once. Package versions are pinned to the date the images were built, and the OpenPose and SCHP code and weights are taken from the images themselves. With all the weights, the folder takes about 21 GB.

## Requirements for Docker

- Linux or WSL2, Python 3.7+, and Docker with Compose v2.
- An NVIDIA GPU and the [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html). The RTX 50 series and newer won't work: PyTorch in the images does not support them.
- GPU memory: on a T4, try-on used up to 5.5 GB, or up to 10.3 GB with `--precision no`. A 6 GB card may be only just enough.
- Disk space: the first run downloads about 21 GB of images (compressed, they take more on disk) and 8 GB of weights. If you try on both tops and other categories, the weights take 11 GB. After that, everything is read from disk.

## Options

| Option | What it does | Default |
|---|---|---|
| `--person` | one or more photos of people | required |
| `--garment` | one or more photos of garments; every person tries on every garment | required |
| `--category` | `upper_body` (tops), `lower_body` (bottoms) or `dresses`, one per run | required |
| `--garment-mask` | garment masks (white garment on black), one for each photo | detected from the background |
| `--out` | folder for the results | `results` |
| `--steps` | number of diffusion steps | `50` |
| `--guidance` | guidance scale: how strongly to follow the condition | `7.5` |
| `--seed` | change it to get a different variant | `1234` |
| `--precision` | `fp16` or `no` (float32, needs about twice the memory) | `fp16` |
| `--weights` | LaDI-VTON weights: `vitonhd` (tops only) or `dresscode` (everything) | `vitonhd` for tops, `dresscode` for the rest |
| `--sd-model` | Hugging Face id of Stable Diffusion 2 Inpainting | `sd2-community/stable-diffusion-2-inpainting` |
| `--no-docker` | folder for the environments when running without Docker | off |
| `--keep` | save the pose, segmentation and masks to `<out>/intermediate` | off |

It is better to pass several garments in one command, because the models are then loaded only once.

```bash
python3 tryon.py --person anna.jpg ivan.jpg --garment shirt.jpg hoodie.png --category upper_body --keep
```

## Which photos work

- **Person:** one person in the frame, facing the camera, both shoulders visible, 3:4 aspect ratio. If there are several people, the largest one gets the garment, but the clothes of the others may be affected too.
- **Garment:** on its own, on a white or plain background. A PNG with a transparent background also works. If the background is busy, pass `--garment-mask`.
- **Framing:** for tops, a photo from the top of the head to the hips works best. Full-length photos distort colours and patterns more often, so crop them. Trousers and dresses need a full-length photo.
- **Category:** the clothing you want to replace must be visible in the photo. For example, a waist-up photo won't work for trousers.

## What to expect from the results

- Colours, stripes, large blocks and the cut of tops usually come out well.
- Small lettering, logos and complex patterns get distorted.
- The length of a garment may adapt to the old clothes: a long dress sometimes comes out short, and wide trousers come out narrow.
- The result is small, up to 384×512 pixels. This is the size LaDI-VTON works with.

![Two results with visible flaws, each next to the original garment](docs/limits.jpg)

*Typical flaws. Left: the lettering is distorted, and the T-shirt took the length of the old crop top. Right: the yellow trim is gone.*

If you don't like the picture, try another `--seed`.

## How it works

![The original photo, the pose, the segmentation and the result](docs/steps.jpg)

| Step | Container | What happens |
|---|---|---|
| 1 | `ladi-vton` | photos are converted to 768×1024, the garment is separated from its background |
| 2 | `pytorch-openpose` | 18 body keypoints are found |
| 3 | `schp` | every pixel of the person is assigned to one of 18 classes: hair, arms, top, trousers and so on |
| 4 | `ladi-vton` | the data is laid out as a VITON-HD or DressCode dataset, the old clothing is erased and the new garment is drawn in |

The containers are separate because the projects need different versions of Python, CUDA and PyTorch. They pass files through the shared `storage` volume, which also holds the downloaded weights. The `detectron2` container is described in `docker-compose.yaml` but is not started: LaDI-VTON does not use DensePose for generation.

### What the script fixes along the way

- **Weights for tops.** LaDI-VTON has two sets of weights. In our tests, the DressCode weights badly distorted T-shirts and polo shirts, while the VITON-HD weights kept the colours and patterns. That is why tops use VITON-HD.
- **Leftovers of the old clothes.** SCHP labels the neck and neckline as face, and LaDI-VTON does not change the face, so the old collar stayed in the picture. For the VITON-HD weights, the neck is separated from the face.
- **Garment background.** The DressCode weights take even a light grey background for fabric, so for them it is brightened to white. An unevenly lit background is separated from the garment as a whole.
- **Unavailable model.** LaDI-VTON downloads `stabilityai/stable-diffusion-2-inpainting`, but that repository no longer opens. The `sd2-community` mirror, which is not affiliated with Stability AI, is used instead.
- **SCHP on newer GPUs.** PyTorch 1.5.1 in the `schp` image does not support GPUs newer than Turing (RTX 20). Segmentation therefore runs on the CPU, which takes seconds per photo.
- **fp16 precision.** Garment warping is always computed in float32, as in later versions of LaDI-VTON. By our calculation, fp16 would shift points by 2 pixels on average, and by more than 10 in places.
- **Hidden arms.** If OpenPose did not find an elbow or a wrist, the missing points are filled in. Otherwise LaDI-VTON erases an extra strip of the background.
- **A different type of clothing.** A skirt is replaced when trying on trousers, and both top and bottom are replaced when trying on a dress. A dress is split at the hip line, and only the half that is needed is replaced. LaDI-VTON on its own would leave the old clothes in place.
- **Waist-up photos.** In these, SCHP may take a T-shirt for a dress. If the hips are not in the frame, the script treats such a "dress" as a top.

## Weights

The OpenPose and SCHP weights are already in the images. The LaDI-VTON, CLIP and Stable Diffusion weights are downloaded to the `storage` volume on the first run.

If you build the images yourself, put these files in place before building:

- `model/body_pose_model.pth` from [pytorch-openpose](https://github.com/Hzzone/pytorch-openpose#download-the-models);
- `exp-schp-201908301523-atr.pth` from [SCHP](https://github.com/GoGoDuck912/Self-Correction-Human-Parsing#simple-out-of-box-extractor), in the project root.

## Troubleshooting

| Problem | What to do |
|---|---|
| `unknown or invalid runtime name: nvidia` | install the NVIDIA Container Toolkit and restart Docker |
| `CUDA out of memory` | close other programs that use the GPU, don't use `--precision no` |
| `both shoulders must be visible` | use a front-facing photo where the shoulders are not cut off |
| `nobody found in the photo` | use a photo where the person is larger and fully in the frame |
| the garment was pasted together with its background | pass `--garment-mask` or a PNG with a transparent background |
| the top came out faded or in the wrong colours | crop the photo to the hips, try another `--seed` |
| the old clothes are visible or too much was erased | run with `--keep` and look at `intermediate/parse` and `intermediate/pose` |

If something fails, the intermediate files stay in the volume, and the script prints the path to them.

Stop the containers:

```bash
docker compose down
```

Remove the containers together with the volume that holds the downloaded weights:

```bash
docker compose down -v
```

## Licences

LaDI-VTON is distributed under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/), which allows non-commercial use only. SCHP is under the MIT licence, and Stable Diffusion 2 is under Open RAIL++-M. The pytorch-openpose repository does not state a licence.

The photos in `docs/` come from the [VITON-HD](https://github.com/shadow2496/VITON-HD) dataset (Choi et al., "VITON-HD: High-Resolution Virtual Try-On via Misalignment-Aware Normalization", CVPR 2021), [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). They were downloaded from the [IDM-VTON](https://huggingface.co/spaces/yisol/IDM-VTON) and [OOTDiffusion](https://huggingface.co/spaces/levihsu/OOTDiffusion) demos (CC BY-NC-SA 4.0), resized and combined into sheets. The poses, segmentation and try-on results were generated from them. These images are for non-commercial use only.

The pictures show tops only. Dresses and trousers were tested on photos from [Dress Code](https://github.com/aimagelab/dress-code), which may be published only for academic purposes.
