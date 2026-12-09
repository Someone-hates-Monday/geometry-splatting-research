"""Capture the production rasterizer at a fixed training camera or replay saved PLYs."""
import json
from argparse import ArgumentParser
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from PIL import Image

from gaussian_renderer import render


@torch.no_grad()
def capture(folder, iteration, cameras, gaussians, pipe, background, kernel_size):
    camera = min(cameras, key=lambda c: c.image_name)
    folder = Path(folder) / f"iteration_{iteration:06d}"
    folder.mkdir(parents=True, exist_ok=True)
    package = render(camera, gaussians, pipe, background, kernel_size, require_depth=True)

    def picture(name, array):
        Image.fromarray((np.clip(array, 0, 1) * 255).round().astype("uint8")).save(folder / name)

    def array(key):
        return package[key].detach().float().cpu().numpy()

    picture("rgb.png", array("render").transpose(1, 2, 0))
    picture("alpha.png", array("mask").squeeze())
    depth = array("median_depth").squeeze()
    np.save(folder / "median_depth.npy", depth)
    valid = np.isfinite(depth) & (depth > 0)
    limits = np.percentile(depth[valid], [2, 98]) if valid.any() else np.array([0., 1.])
    preview = np.zeros_like(depth)
    preview[valid] = .15 + .85 * (1 - np.clip((depth[valid] - limits[0]) / max(np.ptp(limits), 1e-8), 0, 1))
    picture("depth.png", preview)
    normals = array("normal").transpose(1, 2, 0)
    picture("normal.png", np.where(valid[..., None], normals * .5 + .5, 0))
    metadata = dict(iteration=iteration, camera=camera.image_name, gaussians=len(gaussians.get_xyz),
                    depth_display_percentiles_2_98=limits.tolist())
    (folder / "stage.json").write_text(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    from arguments import ModelParams, PipelineParams, get_combined_args
    from scene import GaussianModel, Scene

    parser = ArgumentParser(description=__doc__)
    model = ModelParams(parser, sentinel=True)
    pipeline = PipelineParams(parser)
    parser.add_argument("--output", required=True)
    args = get_combined_args(parser)
    dataset = model.extract(args)
    checkpoints = sorted((Path(dataset.model_path) / "point_cloud").glob("iteration_*/point_cloud.ply"),
                         key=lambda p: int(p.parent.name.split("_")[-1]))
    if not checkpoints:
        parser.error("No saved Gaussian point clouds in model directory")
    with TemporaryDirectory() as scratch, torch.no_grad():
        # Scene writes its camera and neighbor cache. Keep the archived run read-only.
        dataset.model_path = scratch
        torch.manual_seed(0)
        g = GaussianModel(dataset.sh_degree, dataset.sg_degree)
        scene = Scene(dataset, g, shuffle=False)
        cams = scene.getTrainCameras()
        if dataset.disable_filter3D:
            g.reset_3D_filter()
        else:
            g.compute_3D_filter(cameras=cams)
        bg = torch.full((3,), float(dataset.white_background), device="cuda")
        capture(args.output, 0, cams, g, pipeline.extract(args), bg, dataset.kernel_size)
        for checkpoint in checkpoints:
            g.load_ply(str(checkpoint))
            capture(args.output, int(checkpoint.parent.name.split("_")[-1]), cams, g,
                    pipeline.extract(args), bg, dataset.kernel_size)
