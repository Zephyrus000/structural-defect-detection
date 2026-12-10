"""Attribution, equal-budget perturbation, and image-cluster statistics."""

import math
from collections import defaultdict

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter

FRACTIONS = np.array([0, 0.10, 0.25, 0.50, 0.75, 0.90, 1.0])


def attribution(feature, gradient, sigma):
    activation = feature.detach().cpu().numpy()[0]
    weights = gradient.detach().cpu().numpy()[0]
    return {
        "gradcam": np.maximum((weights.mean((1, 2), keepdims=True) * activation).sum(0), 0),
        "hirescam": np.maximum((weights * activation).sum(0), 0),
        "odam": np.maximum((gaussian_filter(weights, (0, sigma, sigma),
                                           mode="constant") * activation).sum(0), 0),
    }


def project_cam(grid, shape, content):
    left, top, right, bottom = content
    cam = cv2.resize(grid, (shape[1], shape[0]), interpolation=cv2.INTER_LINEAR)
    valid = np.zeros(shape, np.float32)
    crop = cam[top:bottom, left:right]
    if not np.isfinite(crop).all():
        raise ValueError("nonfinite attribution")
    if crop.max() > 0:
        valid[top:bottom, left:right] = crop / crop.max()
    return valid


def patch_choices(cam, content, box, side, rng):
    """Use a global CAM maximum and independent, separately labeled controls."""
    left, top, right, bottom = content
    if min(right-left, bottom-top) < side:
        return []
    integral = cv2.integral(cam[top:bottom, left:right], sdepth=cv2.CV_64F)
    masses = integral[side:, side:] + integral[:-side, :-side]
    masses -= integral[side:, :-side] + integral[:-side, side:]
    yh, xh = np.unravel_index(masses.argmax(), masses.shape)
    if masses[yh, xh] <= 0:
        return []
    bx1, by1, bx2, by2 = np.asarray(box) - [left, top, left, top]
    y, x = np.ogrid[:masses.shape[0], :masses.shape[1]]
    overlap_x = (np.minimum(x+side, bx2) - np.maximum(x, bx1)).clip(min=0)
    overlap_y = (np.minimum(y+side, by2) - np.maximum(y, by1)).clip(min=0)
    overlaps = overlap_y * overlap_x / (side * side)
    distance = (y-yh)**2 + (x-xh)**2
    disjoint = (abs(y-yh) >= side) | (abs(x-xh) >= side)
    nearby = disjoint & (distance <= (2*side)**2)

    def bounds(iy, ix):
        return int(left+ix), int(top+iy), int(left+ix+side), int(top+iy+side)

    def lowest(eligible):
        if not np.any(eligible):
            return None
        minimum = masses[eligible].min()
        candidates = np.argwhere(eligible & (masses <= minimum + 1e-9))
        return bounds(*candidates[np.argmin(distance[tuple(candidates.T)])])

    result = [("high", bounds(yh, xh))]
    discrepancy = np.abs(overlaps - overlaps[yh, xh])
    locations = np.argwhere(nearby & (discrepancy <= 0.15))
    if len(locations) < 4:
        candidates = np.argwhere(nearby)
        order = np.argsort(discrepancy[tuple(candidates.T)], kind="stable")
        locations = candidates[order[:min(32, len(order))]]
    if len(locations):
        result.extend(("random_nearby", bounds(*locations[i]))
                      for i in rng.choice(len(locations), min(4, len(locations)), replace=False))
    low = lowest(disjoint & (overlaps >= 1 - 1e-9))
    if low is not None:
        result.append(("low", low))
    outside = np.argwhere(nearby & (overlaps == 0))
    if len(outside):
        result.append(("background", bounds(*outside[rng.integers(len(outside))])))
    elif np.any(disjoint & (overlaps == 0)):
        eligible = disjoint & (overlaps == 0)
        nearest = np.argmin(np.where(eligible, distance, np.inf))
        result.append(("background", bounds(*np.unravel_index(nearest, masses.shape))))
    return result


def perturbed_patch(image, blurred, patch):
    x1, y1, x2, y2 = patch
    output = image.copy()
    output[y1:y2, x1:x2] = blurred[y1:y2, x1:x2]
    return output


def patch_overlap(patch, box):
    a, b, c, d = patch
    x, y, r, t = box
    return float(max(0, min(c, r)-max(a, x)) * max(0, min(d, t)-max(b, y))
                 / ((c-a)*(d-b)))


def adaptive_patch(box):
    w, h = np.asarray(box[2:4]) - box[:2]
    return int(np.clip(round(math.sqrt(max(w*h, 0)) / 2), 32, 256))


def curve_orders(cams, content, seed):
    left, top, right, bottom = content
    rng = np.random.default_rng(seed)
    permutation = rng.permutation((bottom-top)*(right-left))
    orders = {"random": permutation}
    for name, cam in cams.items():
        values = cam[top:bottom, left:right].ravel()
        ordered = permutation[np.argsort(values[permutation], kind="stable")]
        orders[f"{name}/low"] = ordered
        orders[f"{name}/high"] = ordered[::-1]
    return orders


def curve_inputs(image, blurred, content, orders):
    left, top, right, bottom = content
    flat_blur = blurred[top:bottom, left:right].reshape(-1, 3)
    for name, order in orders.items():
        for step in range(1, len(FRACTIONS)-1):
            count = round(float(FRACTIONS[step]) * len(order))
            selected = order[:count]
            rows, columns = np.divmod(selected, right-left)
            output = image.copy()
            output[rows+top, columns+left] = flat_blur[selected]
            yield (name, step, count), output


def cluster_stats(observations, seed=42):
    """Summarize paired per-box effects, resampling whole source images."""
    clusters = defaultdict(list)
    for key, value in observations:
        clusters[key].append(value)
    if not clusters:
        return {"n": 0, "n_images": 0}
    values = np.array([value for group in clusters.values() for value in group])
    lo, hi = np.quantile(values, [0.25, 0.75])
    n = len(clusters)
    ci = None
    if n > 1:
        counts = np.array([len(group) for group in clusters.values()])
        totals = np.array([sum(group) for group in clusters.values()])
        sampled = np.random.default_rng(seed).integers(n, size=(10000, n))
        distribution = totals[sampled].sum(1) / counts[sampled].sum(1)
        ci = np.quantile(distribution, [0.025, 0.975]).tolist()
    return {
        "n": len(values), "n_images": n, "mean": float(values.mean()),
        "median": float(np.median(values)), "sd": float(values.std(ddof=1)) if len(values)>1 else None,
        "q1": float(lo), "q3": float(hi), "iqr": float(hi-lo), "ci95": ci,
        "positive_fraction": float((values > 0).mean()),
    }


def spatial_metrics(cam, content, reference):
    left, top, right, bottom = content
    total = float(cam.sum(dtype=np.float64))
    if total == 0:
        return {"available": False}
    result = {"available": True,
              "positive_area_fraction": float((cam[top:bottom,left:right] > 0).mean())}
    if reference is not None:
        reference = np.asarray(reference)
        if reference.shape == cam.shape:
            mask = reference.astype(bool)
        else:
            x1, y1, x2, y2 = np.rint(reference).astype(int)
            mask = np.zeros(cam.shape, bool)
            mask[max(y1,top):min(y2,bottom), max(x1,left):min(x2,right)] = True
        area = float(mask[top:bottom,left:right].mean())
        energy = float(cam[mask].sum(dtype=np.float64) / total)
        result |= {"energy_ratio": energy, "region_area_fraction": area,
                   "area_normalized_energy": energy / area if area else None,
                   "pointing_hit": bool(mask.flat[cam.argmax()])}
    return result
