"""Experimental local TSDF recovery from the current model's cached observations."""
import time
import numpy as np
import open3d as o3d
from scipy.spatial import cKDTree


def open_boundary(mesh):
    faces = np.asarray(mesh.triangles)
    edges = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    edges.sort(axis=1)
    keys = edges.astype(np.uint64)
    keys = (keys[:, 0] << 32) | keys[:, 1]
    _, first, counts = np.unique(keys, return_index=True, return_counts=True)
    return edges[first[counts == 1]]


def integrate_local_blocks(keys, observations, voxel_size, depth_scale, depth_max, truncation):
    local = o3d.t.geometry.VoxelBlockGrid(
        attr_names=("tsdf", "weight", "color"), attr_dtypes=(o3d.core.float32,) * 3,
        attr_channels=(1, 1, 3), voxel_size=voxel_size, block_resolution=16,
        block_count=len(keys), device=o3d.core.Device("CPU:0"))
    lookup = local.hashmap()
    lookup.activate(o3d.core.Tensor(keys))
    for depth, color, intrinsic, extrinsic in observations:
        visible = local.compute_unique_block_coordinates(
            depth, intrinsic, extrinsic, depth_scale, depth_max, truncation)
        _, permitted = lookup.find(visible)
        visible = visible[permitted]
        if visible.shape[0]:
            local.integrate(visible, depth, color, intrinsic, extrinsic,
                            depth_scale, depth_max, truncation)
    return local


def repair_tsdf(primary, mesh, observations, voxel_size, depth_scale, depth_max, truncation,
                blend_near_boundary=False, repair_region=False, view_context=None, fallback_band=None,
                view_halo_blocks=1):
    """Add better-supported voxels near open edges, preserving supported primary voxels."""
    edges = open_boundary(mesh)
    stats = {"boundary_edges": len(edges), "candidate_blocks": 0, "updated_voxels": 0}
    if not len(edges):
        return stats, None, None
    vertices = np.asarray(mesh.vertices)
    boundary = np.concatenate([vertices[np.unique(edges)], vertices[edges].mean(axis=1)])
    tree = cKDTree(boundary)
    radius = (8 if blend_near_boundary else 4) * voxel_size
    block_width = 16 * voxel_size
    primary_map = primary.hashmap()
    active = primary_map.active_buf_indices()
    active_keys = primary_map.key_tensor()[active].numpy()
    # A block can intersect the repair band even if its center is farther away.
    center = (active_keys + .5) * block_width
    if repair_region:
        # Include complete occupied blocks touched by the open boundary and its immediate halo.
        shifts = voxel_size * 4 * np.asarray([[0,0,0], [1,0,0], [-1,0,0],
            [0,1,0], [0,-1,0], [0,0,1], [0,0,-1]])
        marked = np.floor((boundary[:,None,:] + shifts[None,:,:]) / block_width)
        marked = {tuple(row) for row in marked.reshape(-1,3).astype(np.int32)}
        keep = np.array([tuple(row) in marked for row in active_keys], dtype=bool)
    else:
        keep = tree.query(center)[0] <= radius + np.sqrt(3) * block_width / 2
    keys = np.ascontiguousarray(active_keys[keep])
    stats["candidate_blocks"] = len(keys)
    if not len(keys):
        return stats, None, None
    donor_keys = keys
    fallback_keys = None
    if view_context is not None:
        observation, box = view_context
        depth, _, intrinsic, extrinsic = observation
        height, width = depth.as_tensor().shape[:2]
        K, w2c = intrinsic.numpy(), extrinsic.numpy()
        world = (keys + .5)*block_width
        camera = world @ w2c[:3,:3].T + w2c[:3,3]
        z = camera[:,2]
        x = (camera[:,0]/np.where(z > 0,z,1)*K[0,0]+K[0,2])/width
        y = (camera[:,1]/np.where(z > 0,z,1)*K[1,1]+K[1,2])/height
        x0,y0,x1,y1 = box
        around = keys[(z>0)&(x>x0-.04)&(x<x1+.04)&(y>y0-.04)&(y<y1+.04)]
        axis = np.arange(-view_halo_blocks, view_halo_blocks + 1)
        offsets = np.stack(np.meshgrid(axis, axis, axis, indexing="ij"), axis=-1).reshape(-1, 3)
        halo = (around[:,None,:]+offsets[None,:,:]).reshape(-1,3).astype(np.int32)
        fallback_keys = np.unique(halo, axis=0)
        donor_keys = np.unique(np.concatenate([keys, fallback_keys]), axis=0)
        stats["donor_halo_blocks"] = len(donor_keys)-len(keys)
        stats["view_halo_blocks"] = view_halo_blocks
    wide = 8.0
    local = integrate_local_blocks(donor_keys, observations, voxel_size, depth_scale, depth_max, wide)
    local_map = local.hashmap()
    key_tensor = o3d.core.Tensor(keys)
    source, source_exists = local_map.find(key_tensor)
    target, target_exists = primary_map.find(key_tensor)
    if not (source_exists.numpy().all() and target_exists.numpy().all()):
        raise RuntimeError("Local TSDF block correspondence failed")

    local_weight = local.attribute("weight").numpy().reshape(-1)
    primary_weight = primary.attribute("weight").numpy().reshape(-1)
    local_tsdf = local.attribute("tsdf").numpy().reshape(-1)
    primary_tsdf = primary.attribute("tsdf").numpy().reshape(-1)
    local_color = local.attribute("color").numpy().reshape(-1, 3)
    primary_color = primary.attribute("color").numpy().reshape(-1, 3)
    for start in range(0, len(keys), 64):
        matched = slice(start, start + 64)
        positions, source_indices = local.voxel_coordinates_and_flattened_indices(source[matched])
        _, target_indices = primary.voxel_coordinates_and_flattened_indices(target[matched])
        src, dst = source_indices.numpy(), target_indices.numpy()
        eligible = local_weight[src] >= 3
        if not (blend_near_boundary or repair_region):
            eligible &= primary_weight[dst] < 3
        selected = np.flatnonzero(eligible)
        if not repair_region:
            distances = tree.query(positions.numpy()[selected])[0]
            in_band = distances < radius if blend_near_boundary else distances <= radius
            selected = selected[in_band]
        src, dst = src[selected], dst[selected]
        candidate = np.clip(local_tsdf[src] * (wide / truncation), -1, 1)
        weak = primary_weight[dst] < 3
        if blend_near_boundary:
            # Full wide-band contribution within 4h, with a linear taper to zero at 8h.
            alpha = np.clip(2 * (1 - distances[in_band] / radius), 0, 1)
            alpha[weak] = 1
            primary_tsdf[dst] += alpha * (candidate - primary_tsdf[dst])
            primary_color[dst] += alpha[:, None] * (local_color[src] - primary_color[dst])
        else:
            primary_tsdf[dst] = candidate
            primary_color[dst] = local_color[src]
        primary_weight[dst[weak]] = local_weight[src[weak]]
        stats["updated_voxels"] += len(dst)
    donor = local.extract_triangle_mesh().to_legacy() if view_context is not None else None
    fallback = None
    if fallback_band is not None and fallback_keys is not None and len(fallback_keys):
        started = time.perf_counter()
        fallback = integrate_local_blocks(
            fallback_keys, observations, voxel_size, depth_scale, depth_max, fallback_band
        ).extract_triangle_mesh().to_legacy()
        stats["fallback_band"] = fallback_band
        stats["fallback_blocks"] = len(fallback_keys)
        stats["fallback_fusion_seconds"] = time.perf_counter() - started
    return stats, donor, fallback


def fill_view_gaps(mesh, donor, observation, roi, width=1900):
    """Append donor faces visible through gaps in a requested image rectangle."""
    empty = {"eligible_pixels": 0, "triangles_added": 0, "recovered_pixels": 0}
    if donor is None or not len(donor.triangles):
        return mesh, empty
    depth, _, intrinsic, extrinsic = observation
    K, w2c = intrinsic.numpy(), extrinsic.numpy()
    height0, width0 = depth.as_tensor().shape[:2]
    height = round(width * height0 / width0)
    x0, y0, x1, y1 = roi
    y, x = np.mgrid[int(y0*height):int(np.ceil(y1*height)),
                   int(x0*width):int(np.ceil(x1*width))]
    sx, sy = width / width0, height / height0
    c2w = np.linalg.inv(w2c)
    camera_directions = np.stack([
        (x - width/2) / (K[0,0]*sx), (y - height/2) / (K[1,1]*sy), np.ones_like(x)
    ], axis=-1)
    directions = camera_directions @ c2w[:3,:3].T
    origins = np.broadcast_to(c2w[:3,3], directions.shape)
    rays = o3d.core.Tensor(np.concatenate([origins,directions],axis=-1).astype(np.float32))

    def cast(model):
        scene = o3d.t.geometry.RaycastingScene()
        scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(model))
        return scene.cast_rays(rays)

    before, source = cast(mesh), cast(donor)
    missing = ~np.isfinite(before["t_hit"].numpy()) & np.isfinite(source["t_hit"].numpy())
    selected = np.unique(source["primitive_ids"].numpy()[missing])
    if not len(selected):
        return mesh, empty
    faces = np.asarray(donor.triangles)[selected]
    vertices, reindex = np.unique(faces, return_inverse=True)
    patch = o3d.geometry.TriangleMesh(
        o3d.utility.Vector3dVector(np.asarray(donor.vertices)[vertices]),
        o3d.utility.Vector3iVector(reindex.reshape(-1,3)))
    patch.vertex_colors = o3d.utility.Vector3dVector(np.asarray(donor.vertex_colors)[vertices])
    if donor.has_vertex_normals():
        patch.vertex_normals = o3d.utility.Vector3dVector(np.asarray(donor.vertex_normals)[vertices])
    else:
        patch.compute_vertex_normals()
    merged = mesh + patch
    after = np.isfinite(cast(merged)["t_hit"].numpy())
    return merged, {"eligible_pixels": int(missing.sum()), "triangles_added": int(len(selected)),
                    "recovered_pixels": int((missing & after).sum())}
