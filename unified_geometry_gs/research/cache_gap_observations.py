"""Export same-model depth observations for the multi-scene gap pilot."""
from argparse import ArgumentParser
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from arguments import ModelParams, PipelineParams, get_combined_args
from gaussian_renderer import render
from scene import GaussianModel, Scene


def main():
    parser = ArgumentParser()
    model, pipeline = ModelParams(parser, sentinel=True), PipelineParams(parser)
    parser.add_argument("--dest", required=True)
    parser.add_argument("--stride", type=int, default=16)
    parser.add_argument("--holdout", nargs="*", default=[])
    args = get_combined_args(parser)
    config = model.extract(args)
    gaussians = GaussianModel(config.sh_degree, config.sg_degree)
    scene = Scene(config, gaussians, load_iteration=30000, shuffle=False)
    cams = scene.getTrainCameras()
    anchors = [c for c in cams if int(c.image_name) % args.stride == 0 and c.image_name not in args.holdout]
    dest = Path(args.dest)
    dest.mkdir(parents=True, exist_ok=False)
    names = {c.image_name for c in anchors}
    neighbors = {}
    for cam in anchors:
        near = [cams[int(i)].image_name for i in cam.nearest_id
                if cams[int(i)].image_name not in args.holdout][:4]
        neighbors[cam.image_name] = near
        names.update(near)
    import json
    (dest/"neighbors.json").write_text(json.dumps(neighbors, indent=2))
    for cam in cams:
        if cam.image_name not in names:
            continue
        with torch.no_grad():
            obs = render(cam, gaussians, pipeline.extract(args), torch.ones(3, device="cuda"), config.kernel_size)
            depth = obs["median_depth"].squeeze().cpu().numpy()
            support = obs["mask"].squeeze().cpu().numpy() > .7
            if cam.gt_mask is not None:
                support &= cam.gt_mask.squeeze().cpu().numpy() >= .5
            rgb = obs["render"].permute(1, 2, 0).clamp(0, 1).mul(255).byte().cpu().numpy()
            np.savez(dest/(cam.image_name+".npz"), depth=np.where(support, depth, 0), rgb=rgb,
                     k=[cam.Fx,cam.Fy,cam.Cx,cam.Cy], w2c=cam.world_view_transform.T.cpu().numpy())


if __name__ == "__main__":
    main()
