#!/usr/bin/env python3
"""Virtual try-on for your own photos: OpenPose + SCHP + LaDI-VTON.

    python3 tryon.py --person me.jpg --garment tshirt.jpg --category upper_body

The host part only needs Python 3.7+ and Docker. It copies the photos and this very file
into the shared `storage` volume and runs one step per container. With --no-docker the steps run
in local copies of the same environments, for example on Kaggle or Colab.

    _prepare  ladi-vton         photos -> 768x1024 images and garment masks
    _pose     pytorch-openpose  person -> 18 body keypoints
    _parse    schp              person -> clothes and body segmentation
    _tryon    ladi-vton         all of the above, laid out as VITON-HD or DressCode -> result

The containers run Python 3.7, 3.8 and 3.10, so keep the syntax 3.7-compatible and import
third-party packages only inside the steps.
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import tarfile
import tempfile
import urllib.request
import uuid
from pathlib import Path

REPO = Path(__file__).resolve().parent
PYTHON = {"ladi-vton": "python3.10", "pytorch-openpose": "python3.7", "schp": "python3.8"}
# --no-docker: the environments follow the Dockerfiles, with the packages of the day the images were built.
IMAGES_BUILT = "2023-07-07"
LOCAL_ENVIRONMENTS = {
    "ladi-vton": ["3.10"],
    # The image has Python 3.7, which uv does not provide. These are the versions it would get there.
    "pytorch-openpose": ["3.8", "torch==1.13.1", "torchvision==0.14.1", "numpy==1.21.6"],
    "schp": ["3.8"],
}
STEPS = [
    ("_prepare", "ladi-vton", "Preparing the photos"),
    ("_pose", "pytorch-openpose", "Detecting the pose"),
    ("_parse", "schp", "Segmenting clothes and body (on the CPU)"),
    ("_tryon", "ladi-vton", "Generating the try-on"),
]

# LaDI-VTON hardcodes this model id, but the repository is no longer available on Hugging Face.
ORIGINAL_SD_MODEL = "stabilityai/stable-diffusion-2-inpainting"
MIRROR_SD_MODEL = "sd2-community/stable-diffusion-2-inpainting"

WIDTH, HEIGHT = 768, 1024  # DressCode image size
KEYPOINT_SCALE = 384 / WIDTH  # DressCode keypoints are stored for 384x512
RESULT_SCALE = 384 / WIDTH  # LaDI-VTON generates 384x512
WHITE_ENOUGH = 245  # the background of a garment photo that needs no mask

# Indices of the 18 ATR classes, which are the same as in DressCode.
UPPER_CLOTHES, SKIRT, PANTS, DRESS = 4, 5, 6, 7
# LaDI-VTON erases exactly one class per category. Without this mapping a skirt would stay
# visible under new trousers, and a T-shirt with jeans would stay visible under a new dress.
ERASED_CLASS = {"upper_body": UPPER_CLOTHES, "lower_body": PANTS, "dresses": DRESS}
TREAT_AS_ERASED = {"upper_body": [], "lower_body": [SKIRT], "dresses": [UPPER_CLOTHES, SKIRT, PANTS]}

# LaDI-VTON has separate weights trained on VITON-HD, which has other class indices and keypoint order.
# The bag, the belt and the scarf get the indices of clothes that LaDI-VTON keeps.
ATR_TO_VITONHD = [0, 1, 2, 4, 5, 12, 9, 6, 9, 18, 19, 13, 16, 17, 14, 15, 9, 1]
COCO_TO_BODY25 = [0, 1, 2, 3, 4, 5, 6, 7, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18]
VITONHD_FACE, VITONHD_NECK = 13, 10

NOSE, NECK = 0, 1
R_SHOULDER, R_ELBOW, R_WRIST, L_SHOULDER, L_ELBOW, L_WRIST, R_HIP, L_HIP = 2, 3, 4, 5, 6, 7, 8, 11


# --------------------------------------------------------------------------- host

def parse_args():
    parser = argparse.ArgumentParser(
        description="Virtual try-on for your own photos: OpenPose + SCHP + LaDI-VTON.")
    parser.add_argument("--person", type=Path, nargs="+", required=True, help="photo(s) of a person")
    parser.add_argument("--garment", type=Path, nargs="+", required=True,
                        help="photo(s) of a garment; every person is combined with every garment")
    parser.add_argument("--category", choices=sorted(ERASED_CLASS), required=True, help="type of the garment(s)")
    parser.add_argument("--garment-mask", type=Path, nargs="+", default=[],
                        help="white-on-black mask per garment, if the background is not plain")
    parser.add_argument("--out", type=Path, default=Path("results"), help="output folder (default: results)")
    parser.add_argument("--steps", type=int, default=50, help="diffusion steps (default: 50)")
    parser.add_argument("--guidance", type=float, default=7.5, help="guidance scale (default: 7.5)")
    parser.add_argument("--seed", type=int, default=1234, help="random seed (default: 1234)")
    parser.add_argument("--precision", choices=["fp16", "no"], default="fp16",
                        help="'no' means float32 and needs about twice the GPU memory (default: fp16)")
    parser.add_argument("--weights", choices=["auto", "dresscode", "vitonhd"], default="auto",
                        help="LaDI-VTON weights; auto: vitonhd for upper_body, dresscode for the rest")
    parser.add_argument("--sd-model", default=MIRROR_SD_MODEL,
                        help="Hugging Face id of Stable Diffusion 2 inpainting (default: %(default)s)")
    parser.add_argument("--no-docker", type=Path, metavar="DIR",
                        help="run without Docker, in environments that are created in DIR on first use (needs uv)")
    parser.add_argument("--keep", action="store_true",
                        help="also save masks, keypoints and segmentation to <out>/intermediate")
    args = parser.parse_args()

    for path in args.person + args.garment + args.garment_mask:
        if not path.is_file():
            parser.error("file not found: {}".format(path))
    if args.garment_mask and len(args.garment_mask) != len(args.garment):
        parser.error("--garment-mask needs one mask per garment")
    if args.weights == "auto":
        args.weights = "vitonhd" if args.category == "upper_body" else "dresscode"
    if args.weights == "vitonhd" and args.category != "upper_body":
        parser.error("--weights vitonhd only supports --category upper_body")
    return args


class Docker:
    """Runs the steps in the containers of docker-compose.yaml."""

    place = "the ladi-vton container: /workspace/"

    @staticmethod
    def compose(*args):
        command = ["docker", "compose", "-f", str(REPO / "docker-compose.yaml")] + [str(arg) for arg in args]
        try:
            subprocess.run(command, check=True)
        except FileNotFoundError:
            sys.exit("Docker is not installed or not on PATH. To run without it, see --no-docker.")

    def start(self):
        self.compose("up", "-d", *PYTHON)

    def run(self, service, *command):
        self.compose("exec", "-T", "-w", "/workspace",
                     # Keep downloaded weights in the volume, otherwise they vanish with the container.
                     "-e", "HF_HOME=/workspace/storage/cache/huggingface",
                     "-e", "TORCH_HOME=/workspace/storage/cache/torch",
                     "-e", "PYTHONUNBUFFERED=1", service, PYTHON[service], *command)

    def upload(self, folder, job_dir):
        self.compose("cp", "{}/.".format(folder), "ladi-vton:/workspace/" + job_dir)

    def download(self, source, target):
        self.compose("cp", "ladi-vton:/workspace/{}/.".format(source), target)

    def remove(self, job_dir):
        self.compose("exec", "-T", "-w", "/workspace", "ladi-vton", "rm", "-rf", job_dir)


class Local:
    """Runs the steps in folders that mirror /workspace of the containers."""

    def __init__(self, root):
        self.root = root.resolve()
        self.storage = self.root / "storage"
        self.place = "{}/".format(self.root)

    def start(self):
        if shutil.which("uv") is None:
            sys.exit("--no-docker needs uv: pip install uv")
        self.storage.mkdir(parents=True, exist_ok=True)
        for service, (version, *packages) in LOCAL_ENVIRONMENTS.items():
            home = self.root / service
            if (home / ".ready").exists():
                continue
            print("    creating {}".format(home), flush=True)
            shutil.rmtree(str(home), ignore_errors=True)
            self.unpack_image("xmarva/" + service, home)
            python = str(home / "venv" / "bin" / "python")
            subprocess.run(["uv", "venv", "-q", "--python", version, str(home / "venv")], check=True)
            subprocess.run(["uv", "pip", "install", "-q", "--python", python, "--exclude-newer", IMAGES_BUILT,
                            "setuptools", "-r", str(home / "requirements.txt")] + packages, check=True)
            (home / "storage").symlink_to(self.storage)
            (home / ".ready").touch()

    @staticmethod
    def unpack_image(image, home):
        """Extract the last layer of an image: `COPY . /workspace`, that is the code and the weights."""
        def get(url, token=None, accept="*/*"):
            request = urllib.request.Request(url, headers={"Accept": accept})
            if token:
                request.add_unredirected_header("Authorization", "Bearer " + token)
            return urllib.request.urlopen(request)

        token = json.load(get("https://auth.docker.io/token?service=registry.docker.io&scope=repository:"
                              "{}:pull".format(image)))["token"]
        registry = "https://registry-1.docker.io/v2/{}/".format(image)
        manifest = json.load(get(registry + "manifests/v0", token,
                                 "application/vnd.docker.distribution.manifest.v2+json"))
        safe = {"filter": "data"} if hasattr(tarfile, "data_filter") else {}
        with get(registry + "blobs/" + manifest["layers"][-1]["digest"], token) as response:
            with tarfile.open(fileobj=response, mode="r|gz") as layer:
                for member in layer:
                    top, _, member.name = member.name.partition("/")
                    if top == "workspace" and member.name.partition("/")[0] not in ("", ".git"):
                        layer.extract(member, str(home), **safe)

    def run(self, service, *command):
        cache = self.storage / "cache"
        environment = dict(os.environ, HF_HOME=str(cache / "huggingface"), TORCH_HOME=str(cache / "torch"),
                           PYTHONUNBUFFERED="1", MPLBACKEND="Agg")
        home = self.root / service
        subprocess.run([str(home / "venv" / "bin" / "python"), *command], cwd=str(home), env=environment, check=True)

    def upload(self, folder, job_dir):
        shutil.copytree(str(folder), str(self.root / job_dir))

    def download(self, source, target):
        for path in (self.root / source).iterdir():
            shutil.copy(str(path), str(target))

    def remove(self, job_dir):
        shutil.rmtree(str(self.root / job_dir))


def write_job(args, folder):
    """Collect everything the containers need in one folder."""
    (folder / "input").mkdir()

    def add(kind, paths):
        names = []
        for index, path in enumerate(paths):
            names.append("{}{}".format(kind, index))
            shutil.copyfile(str(path), str(folder / "input" / names[-1]))
        return names

    people = add("person", args.person)
    garments = add("garment", args.garment)
    add("mask", args.garment_mask)

    pairs, used = [], set()
    for person, person_path in zip(people, args.person):
        for garment, garment_path in zip(garments, args.garment):
            name = base = "{}__{}".format(person_path.stem, garment_path.stem)
            suffix = 2
            while name in used:
                name = "{}_{}".format(base, suffix)
                suffix += 1
            used.add(name)
            pairs.append({"id": "{:06d}".format(len(pairs)), "person": person, "garment": garment, "name": name})

    job = {"category": args.category, "people": people, "garments": garments, "pairs": pairs,
           "steps": args.steps, "guidance": args.guidance, "seed": args.seed,
           "precision": args.precision, "weights": args.weights, "sd_model": args.sd_model}
    (folder / "job.json").write_text(json.dumps(job, ensure_ascii=False), encoding="utf-8")
    shutil.copyfile(str(Path(__file__).resolve()), str(folder / "tryon.py"))
    return job


def run_host():
    args = parse_args()
    runner = Local(args.no_docker) if args.no_docker else Docker()
    job_dir = "storage/job-{}".format(uuid.uuid4().hex[:8])  # relative to /workspace, same in all containers
    stage = "Starting the environments"
    try:
        print("==> " + stage, flush=True)
        runner.start()

        stage = "Copying the photos"
        with tempfile.TemporaryDirectory() as tmp:
            job = write_job(args, Path(tmp))
            runner.upload(tmp, job_dir)

        for number, (step, service, stage) in enumerate(STEPS, 1):
            print("==> [{}/{}] {}".format(number, len(STEPS), stage), flush=True)
            runner.run(service, job_dir + "/tryon.py", step, job_dir)

        stage = "Copying the results"
        args.out.mkdir(parents=True, exist_ok=True)
        runner.download(job_dir + "/results", args.out)
        if args.keep:
            for name in ("people", "garments", "pose", "parse"):
                target = args.out / "intermediate" / name
                target.mkdir(parents=True, exist_ok=True)
                runner.download("{}/{}".format(job_dir, name), target)
        runner.remove(job_dir)
    except subprocess.CalledProcessError:
        sys.exit("\nFailed at: {}. The reason is in the output above.\n"
                 "Intermediate files, if any, are in {}{}".format(stage, runner.place, job_dir))

    print("\nDone:")
    for pair in job["pairs"]:
        print("  {}".format(args.out / (pair["name"] + ".png")))


# --------------------------------------------------------------------------- shared by the steps

def warn(message):
    print("WARNING: " + message, flush=True)


def find_weights(pattern):
    for prefix in ("", "*/", "*/*/"):
        for path in sorted(Path.cwd().glob(prefix + pattern)):
            return str(path)
    sys.exit("No weights matching {} under {}. See 'Weights' in README.md.".format(pattern, Path.cwd()))


# --------------------------------------------------------------------------- _prepare (ladi-vton)

def fit_to_canvas(image, **pad):
    """Scale an HxWx3 array to fit 768x1024 and pad the rest. Returns the image and the content box."""
    import numpy as np
    from PIL import Image

    height, width = image.shape[:2]
    scale = min(WIDTH / width, HEIGHT / height)
    new_width, new_height = max(1, round(width * scale)), max(1, round(height * scale))
    resized = np.asarray(Image.fromarray(image).resize((new_width, new_height), Image.LANCZOS))
    left, top = (WIDTH - new_width) // 2, (HEIGHT - new_height) // 2
    margins = ((top, HEIGHT - new_height - top), (left, WIDTH - new_width - left), (0, 0))
    return np.pad(resized, margins, **pad), [left, top, left + new_width, top + new_height]


def border_pixels(rgb):
    import numpy as np

    return np.concatenate([rgb[0], rgb[-1], rgb[:, 0], rgb[:, -1]]).astype(np.float32)


def even_background(rgb):
    """Remove a smooth change of light across the background, estimated from the border of the photo."""
    import numpy as np

    height, width = rgb.shape[:2]
    y, x = np.mgrid[-1:1:height * 1j, -1:1:width * 1j].astype(np.float32)
    surface = np.stack([np.ones_like(x), x, y, x * x, y * y, x * y], axis=2)
    border, basis = border_pixels(rgb), border_pixels(surface)
    background = np.median(border, axis=0)
    known = np.abs(border - background).max(axis=1) < 30
    for _ in range(3):
        if known.mean() < 0.5:  # not a plain background
            return rgb
        fit = np.linalg.lstsq(basis[known], border[known], rcond=None)[0]
        known = np.abs(border - basis.dot(fit)).max(axis=1) < 10
    return np.clip(rgb - surface.dot(fit) + background, 0, 255).round().astype(np.uint8)


def garment_mask(rgb):
    """True where the garment is: everything the background colour cannot reach from the border."""
    import cv2
    import numpy as np

    rgb = even_background(rgb)
    background = np.median(border_pixels(rgb), axis=0)
    framed = cv2.copyMakeBorder(rgb, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=background.tolist())
    filled = np.zeros((framed.shape[0] + 2, framed.shape[1] + 2), np.uint8)
    flags = 4 | (255 << 8) | cv2.FLOODFILL_MASK_ONLY | cv2.FLOODFILL_FIXED_RANGE
    cv2.floodFill(framed, filled, (0, 0), 0, (10, 10, 10), (10, 10, 10), flags)
    return filled[2:-2, 2:-2] == 0


def step_prepare(folder, job):
    import numpy as np
    from PIL import Image, ImageOps

    for name in ("people", "garments"):
        (folder / name).mkdir()

    boxes = {}
    for person in job["people"]:
        image = ImageOps.exif_transpose(Image.open(str(folder / "input" / person))).convert("RGB")
        canvas, boxes[person] = fit_to_canvas(np.asarray(image), mode="edge")
        Image.fromarray(canvas).save(str(folder / "people" / (person + ".jpg")), quality=95)
    (folder / "boxes.json").write_text(json.dumps(boxes))

    for index, garment in enumerate(job["garments"]):
        image = ImageOps.exif_transpose(Image.open(str(folder / "input" / garment))).convert("RGBA")
        rgb, alpha = np.asarray(image.convert("RGB")), np.asarray(image)[:, :, 3]
        custom = folder / "input" / "mask{}".format(index)
        on_white = False
        if custom.exists():
            given = ImageOps.exif_transpose(Image.open(str(custom))).convert("L").resize(image.size)
            mask = np.asarray(given) > 127
        elif alpha.min() < 128:
            mask = alpha > 127
        elif np.median(border_pixels(rgb), axis=0).min() >= WHITE_ENOUGH:
            # A mask could only wash out the folds of white clothes, so brighten the photo instead.
            # VITON-HD itself has such backgrounds, but the DressCode weights would paint them as fabric.
            on_white, mask = True, np.ones(rgb.shape[:2], bool)
            if job["weights"] == "dresscode":
                rgb = np.minimum(rgb * (255 / np.median(border_pixels(rgb), axis=0)), 255).round()
        else:
            mask = garment_mask(rgb)

        if mask.mean() > 0.97 and not on_white:
            warn("garment #{}: no plain background found, it will be used together with the garment. "
                 "Use a photo on a plain background or pass --garment-mask.".format(index + 1))
        elif mask.mean() < 0.05:
            warn("garment #{}: almost nothing stands out from the background. "
                 "Pass --garment-mask if the result is wrong.".format(index + 1))

        white = np.where(mask[:, :, None], rgb, 255).astype(np.uint8)
        canvas, _ = fit_to_canvas(white, mode="constant", constant_values=255)
        mask_canvas, _ = fit_to_canvas(np.repeat(mask[:, :, None], 3, axis=2).astype(np.uint8) * 255, mode="constant")
        Image.fromarray(canvas).save(str(folder / "garments" / (garment + ".jpg")), quality=95)
        Image.fromarray(mask_canvas).convert("L").save(str(folder / "garments" / (garment + ".png")))


# --------------------------------------------------------------------------- _pose (pytorch-openpose)

def to_dresscode_keypoints(candidate, subset):
    """Turn the pytorch-openpose output into 18 rows of [x, y, score, id] for the largest person."""
    def size(person):
        found = [candidate[int(index)] for index in person[:18] if index >= 0]
        return sum(max(p[axis] for p in found) - min(p[axis] for p in found) for axis in (0, 1))

    if len(subset) == 0:
        return None
    person = max(subset, key=size)
    points = []
    for index in person[:18]:
        if index < 0:
            points.append([0.0, 0.0, 0.0, -1.0])
        else:
            x, y, score = [float(value) for value in candidate[int(index)][:3]]
            points.append([x * KEYPOINT_SCALE, y * KEYPOINT_SCALE, score, float(index)])
    return points


def repair_arms(points):
    """Fill the gaps LaDI-VTON does not expect.

    It draws the arms as one line through both wrists, elbows and shoulders and copes only with
    some of the points missing. In other cases the line would run through the image corner.
    """
    def missing(index):
        return points[index][0] <= 1 and points[index][1] <= 1

    def fill(index, *sources):
        position = [sum(points[s][axis] for s in sources) / len(sources) for axis in (0, 1)]
        points[index] = position + [0.0, -1.0]

    for shoulder, elbow, wrist in ((R_SHOULDER, R_ELBOW, R_WRIST), (L_SHOULDER, L_ELBOW, L_WRIST)):
        if missing(elbow) and not missing(wrist):
            fill(elbow, shoulder, wrist)
    if missing(R_WRIST) and missing(L_WRIST):
        if missing(L_ELBOW):
            fill(L_ELBOW, L_SHOULDER)
        fill(L_WRIST, L_ELBOW)
    return points


def step_pose(folder, job):
    import cv2
    from src.body import Body

    (folder / "pose").mkdir()
    estimate = Body(find_weights("body_pose_model.pth"))
    for index, person in enumerate(job["people"], 1):
        points = to_dresscode_keypoints(*estimate(cv2.imread(str(folder / "people" / (person + ".jpg")))))
        if points is None:
            sys.exit("person #{}: nobody found in the photo.".format(index))
        if any(points[shoulder][3] < 0 for shoulder in (R_SHOULDER, L_SHOULDER)):
            if job["category"] != "lower_body":
                sys.exit("person #{}: both shoulders must be visible.".format(index))
        else:
            points = repair_arms(points)
        (folder / "pose" / (person + ".json")).write_text(json.dumps({"keypoints": points}))


# --------------------------------------------------------------------------- _parse (schp)

def import_schp_without_cuda():
    """Load SCHP with the pure PyTorch version of its InPlaceABN layer.

    The original layer is compiled for CUDA on first use, and the PyTorch 1.5.1 in this image does
    not support GPUs newer than Turing. ABN, the parent class, does the same in plain PyTorch, except
    that InPlaceABN takes the absolute value of the weights. The published ATR weights evidently do not
    expect that: with ABN 99.98% of the pixels match demo/demo_atr.png of SCHP, with abs() 98.58%.
    """
    import torch
    import torch.utils.cpp_extension as cpp_extension

    compile_extension, cpp_extension.load = cpp_extension.load, lambda *args, **kwargs: None
    try:
        from modules import bn
    finally:
        cpp_extension.load = compile_extension

    bn.InPlaceABNSync.forward = bn.ABN.forward

    torch_load = torch.load
    torch.load = lambda path, **kwargs: torch_load(path, map_location="cpu")
    torch.nn.Module.cuda = lambda self, *args, **kwargs: self
    torch.Tensor.cuda = lambda self, *args, **kwargs: self

    import simple_extractor
    return simple_extractor


def step_parse(folder, job):
    weights = find_weights("exp-schp-*atr*.pth")
    extractor = import_schp_without_cuda()
    sys.argv = ["simple_extractor.py", "--dataset", "atr", "--model-restore", weights,
                "--input-dir", str(folder / "people"), "--output-dir", str(folder / "parse")]
    extractor.main()


# --------------------------------------------------------------------------- _tryon (ladi-vton)

def split_dress(labels, points):
    """Relabel a dress as a top and a skirt, divided at the hips.

    This lets a top or trousers replace a part of a dress. It also fixes photos cropped at the waist,
    where SCHP often takes a T-shirt for a dress: with no hips in sight all of it becomes a top.
    """
    dress = labels == DRESS
    labels[dress] = UPPER_CLOTHES
    if points[R_HIP][3] >= 0 and points[L_HIP][3] >= 0:
        hips = int((points[R_HIP][1] + points[L_HIP][1]) / 2 / KEYPOINT_SCALE)
        labels[hips:][dress[hips:]] = SKIRT


def read_person(folder, job, person):
    """Return the segmentation with the clothes to erase marked as one class, and the keypoints."""
    import numpy as np
    from PIL import Image

    category = job["category"]
    labels = np.array(Image.open(str(folder / "parse" / (person + ".png"))))
    points = json.loads((folder / "pose" / (person + ".json")).read_text())["keypoints"]
    if category != "dresses":
        split_dress(labels, points)
    labels[np.isin(labels, TREAT_AS_ERASED[category])] = ERASED_CLASS[category]
    if (labels == ERASED_CLASS[category]).mean() < 0.005:
        warn("person #{}: found no clothes to replace for the category {}, the garment may not appear "
             "in the result.".format(job["people"].index(person) + 1, category))
    return labels, points


def split_neck(labels, points):
    """Separate the neck and the chest from the face, as in VITON-HD.

    LaDI-VTON never erases the face. SCHP includes the neckline and often a piece of the collar in it,
    so parts of the old clothes would stay.
    """
    import numpy as np

    points = np.array([point[:2] for point in points]) / KEYPOINT_SCALE
    neck = points[NECK] if points[NECK].any() else (points[R_SHOULDER] + points[L_SHOULDER]) / 2
    nose = points[NOSE]
    if not nose.any():
        nose = neck - [0, 0.7 * np.linalg.norm(points[R_SHOULDER] - points[L_SHOULDER])]
    axis = neck - nose
    y, x = np.mgrid[:labels.shape[0], :labels.shape[1]]
    below_chin = (x - nose[0]) * axis[0] + (y - nose[1]) * axis[1] > 0.5 * axis.dot(axis)
    labels[(labels == VITONHD_FACE) & below_chin] = VITONHD_NECK


def build_dataset(folder, job):
    """Lay the files out exactly as LaDI-VTON expects DressCode or VITON-HD. Returns the root."""
    import numpy as np
    from PIL import Image

    vitonhd = job["weights"] == "vitonhd"
    if vitonhd:
        root = folder / "vitonhd"
        data, pairs_file = root / "test", root / "test_pairs.txt"
        images, clothes = "image/{}_0.jpg", "cloth/{}_1.jpg"
        label_maps, keypoints = "image-parse-v3/{}_0.png", "openpose_json/{}_0_keypoints.json"
    else:
        root = folder / "dresscode"
        data = root / job["category"]
        pairs_file = data / "test_pairs_unpaired.txt"
        images, clothes = "images/{}_0.jpg", "images/{}_1.jpg"
        label_maps, keypoints = "label_maps/{}_4.png", "keypoints/{}_2.json"
    masks = "masks/{}_1.png"
    for name in (images, clothes, label_maps, keypoints, masks):
        (data / name).parent.mkdir(parents=True, exist_ok=True)

    people = {}
    for person in job["people"]:
        labels, points = read_person(folder, job, person)
        if vitonhd:
            labels = np.array(ATR_TO_VITONHD, np.uint8)[labels]
            split_neck(labels, points)
            body25 = [[0.0, 0.0, 0.0] for _ in range(25)]
            for index, (x, y, score, _) in zip(COCO_TO_BODY25, points):
                body25[index] = [x / KEYPOINT_SCALE, y / KEYPOINT_SCALE, score]
            pose = {"people": [{"pose_keypoints_2d": sum(body25, [])}]}
        else:
            pose = {"keypoints": points}
        people[person] = Image.fromarray(labels), json.dumps(pose)

    lines = []
    for pair in job["pairs"]:
        number, garment = pair["id"], str(folder / "garments" / pair["garment"])
        shutil.copyfile(str(folder / "people" / (pair["person"] + ".jpg")), str(data / images.format(number)))
        shutil.copyfile(garment + ".jpg", str(data / clothes.format(number)))
        shutil.copyfile(garment + ".png", str(data / masks.format(number)))
        label_map, pose = people[pair["person"]]
        label_map.save(str(data / label_maps.format(number)))
        (data / keypoints.format(number)).write_text(pose)
        lines.append("{0}_0.jpg {0}_1.jpg\n".format(number))
    pairs_file.write_text("".join(lines))
    return root


def redirect_sd_model(replacement):
    """Download Stable Diffusion from another repository. The id is hardcoded in LaDI-VTON's hubconf.py."""
    import huggingface_hub

    download = huggingface_hub.hf_hub_download

    def redirected(repo_id, *args, **kwargs):
        return download(replacement if repo_id == ORIGINAL_SD_MODEL else repo_id, *args, **kwargs)

    huggingface_hub.hf_hub_download = redirected


def keep_warping_in_float32():
    """Run the warping module in float32 even with fp16, as later versions of LaDI-VTON do."""
    import torch

    hub_load = torch.hub.load

    def wrap(module):
        forward = module.forward

        def forward_float32(*inputs):
            dtype = inputs[0].dtype
            output = forward(*[tensor.float() for tensor in inputs])
            if isinstance(output, tuple):
                return tuple(tensor.to(dtype) for tensor in output)
            return output.to(dtype)

        module.forward = forward_float32
        module.to = lambda device, dtype=None: torch.nn.Module.to(module, device)
        return module

    def load(*args, **kwargs):
        loaded = hub_load(*args, **kwargs)
        return tuple(wrap(module) for module in loaded) if kwargs.get("model") == "warping_module" else loaded

    torch.hub.load = load


def step_tryon(folder, job):
    import runpy
    from PIL import Image

    root = build_dataset(folder, job)
    redirect_sd_model(job["sd_model"])
    keep_warping_in_float32()

    sys.path.insert(0, str(Path.cwd() / "src"))
    sys.argv = ["inference.py", "--dataset", job["weights"], "--{}_dataroot".format(job["weights"]), str(root),
                "--category", job["category"], "--test_order", "unpaired", "--output_dir", str(folder / "generated"),
                # Docker gives a container 64 MB of shared memory, too little for data loader workers.
                "--batch_size", "1", "--num_workers", "0", "--use_png",
                "--mixed_precision", job["precision"], "--num_inference_steps", str(job["steps"]),
                "--guidance_scale", str(job["guidance"]), "--seed", str(job["seed"])]
    runpy.run_path(str(Path.cwd() / "src" / "inference.py"), run_name="__main__")

    boxes = json.loads((folder / "boxes.json").read_text())
    (folder / "results").mkdir()
    for pair in job["pairs"]:
        image = Image.open(str(folder / "generated" / "unpaired" / job["category"] / (pair["id"] + "_0.png")))
        box = [round(value * RESULT_SCALE) for value in boxes[pair["person"]]]
        image.crop(box).save(str(folder / "results" / (pair["name"] + ".png")))


def run_step(step, folder):
    sys.path[0] = os.getcwd()  # import the code of the container, not the job folder
    job = json.loads((folder / "job.json").read_text(encoding="utf-8"))
    {"_prepare": step_prepare, "_pose": step_pose, "_parse": step_parse, "_tryon": step_tryon}[step](folder, job)


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] in [step for step, _, _ in STEPS]:
        run_step(sys.argv[1], Path(sys.argv[2]))
    else:
        run_host()
