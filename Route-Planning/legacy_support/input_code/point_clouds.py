from __future__ import annotations

import math
import re
from pathlib import Path
from typing import Any

import numpy as np


POINT_CLOUD_EXTENSIONS = {
    ".las", ".laz", ".ply", ".pcd", ".e57", ".xyz", ".xyzi", ".xyzrgb",
    ".pts", ".ptx", ".asc", ".txt", ".csv",
}


class PointCloudDependencyError(RuntimeError):
    pass


def _load_laspy():
    try:
        import laspy
    except ImportError as exc:
        raise PointCloudDependencyError(
            "缺少点云解析依赖，请安装 laspy 和 lazrs 后重启服务"
        ) from exc
    return laspy


def _load_plyfile():
    try:
        from plyfile import PlyData
    except ImportError as exc:
        raise PointCloudDependencyError(
            "缺少 PLY 点云解析依赖，请安装 plyfile 后重启服务"
        ) from exc
    return PlyData


def _load_pye57():
    try:
        import pye57
    except ImportError as exc:
        raise PointCloudDependencyError(
            "缺少 E57 点云解析依赖，请安装 pye57 后重启服务"
        ) from exc
    return pye57


def _triplet(values: Any) -> list[float]:
    return [round(float(value), 6) for value in list(values)[:3]]


def _unit(vector: np.ndarray, fallback: np.ndarray) -> np.ndarray:
    length = float(np.linalg.norm(vector))
    return vector / length if length > 1e-9 else fallback.copy()


def _viewer_coordinates(positions: np.ndarray) -> np.ndarray:
    """Convert LAS X/Y/Z-up coordinates to the Y-up convention used by Three.js."""
    return np.column_stack((positions[:, 0], positions[:, 2], -positions[:, 1]))


def _fill_surface_grid(values: np.ndarray, fallback: float) -> tuple[np.ndarray, float]:
    valid = np.isfinite(values)
    valid_ratio = float(valid.mean()) if values.size else 0.0
    if not np.any(valid):
        return np.full_like(values, fallback, dtype=np.float64), 0.0
    valid_indexes = np.argwhere(valid)
    filled = values.copy()
    for row, column in np.argwhere(~valid):
        distances = np.square(valid_indexes[:, 0] - row) + np.square(valid_indexes[:, 1] - column)
        nearest = valid_indexes[int(np.argmin(distances))]
        filled[row, column] = values[tuple(nearest)]
    # A small median filter suppresses isolated vegetation and reconstruction spikes.
    smoothed = filled.copy()
    for row in range(filled.shape[0]):
        for column in range(filled.shape[1]):
            window = filled[max(0, row - 1):row + 2, max(0, column - 1):column + 2]
            smoothed[row, column] = float(np.median(window))
    return smoothed, valid_ratio


def _horizontal_basis(horizontal: np.ndarray, *, robust_iterations: int = 0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    center = np.median(horizontal, axis=0)
    working = horizontal
    axis = np.array([1.0, 0.0])
    for _ in range(max(1, robust_iterations + 1)):
        covariance = np.cov(working - center, rowvar=False)
        eigenvalues, eigenvectors = np.linalg.eigh(covariance)
        axis = _unit(eigenvectors[:, int(np.argmax(eigenvalues))], np.array([1.0, 0.0]))
        if axis[0] < 0 or (abs(axis[0]) < 1e-9 and axis[1] < 0):
            axis *= -1
        cross = np.array([-axis[1], axis[0]])
        if not robust_iterations:
            break
        along = (working - center) @ axis
        across = (working - center) @ cross
        keep = (
            (along >= np.percentile(along, 2))
            & (along <= np.percentile(along, 98))
            & (across >= np.percentile(across, 4))
            & (across <= np.percentile(across, 96))
        )
        if int(keep.sum()) < 30:
            break
        working = working[keep]
        center = np.median(working, axis=0)
    return axis, np.array([-axis[1], axis[0]]), center


def _plane_basis(
    normal: np.ndarray,
    preferred_axis: np.ndarray,
    preferred_cross: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Build a stable orthonormal section basis perpendicular to a column axis."""
    vertical = _unit(normal, np.array([0.0, 1.0, 0.0]))
    projected = preferred_axis - vertical * float(np.dot(preferred_axis, vertical))
    if float(np.linalg.norm(projected)) <= 1e-8 and preferred_cross is not None:
        projected = preferred_cross - vertical * float(np.dot(preferred_cross, vertical))
    if float(np.linalg.norm(projected)) <= 1e-8:
        fallback = np.array([1.0, 0.0, 0.0]) if abs(vertical[0]) < 0.85 else np.array([0.0, 0.0, 1.0])
        projected = fallback - vertical * float(np.dot(fallback, vertical))
    section_axis = _unit(projected, np.array([1.0, 0.0, 0.0]))
    section_cross = _unit(np.cross(section_axis, vertical), np.array([0.0, 0.0, 1.0]))
    if preferred_cross is not None and float(np.dot(section_cross, preferred_cross)) < 0:
        section_cross *= -1
    section_axis = _unit(np.cross(vertical, section_cross), section_axis)
    return section_axis, section_cross


def _estimate_column_axis(points: np.ndarray, preferred_up: np.ndarray) -> tuple[np.ndarray, float]:
    """Fit a pier centerline from robust slice centers and reconcile it with the deck normal."""
    up = _unit(preferred_up, np.array([0.0, 1.0, 0.0]))
    projected = points @ up
    lower, upper = np.percentile(projected, [2, 98])
    if upper - lower <= 1e-6:
        return up, 0.0
    edges = np.linspace(lower, upper, 13)
    centers: list[np.ndarray] = []
    minimum = max(6, len(points) // 5000)
    for low, high in zip(edges[:-1], edges[1:]):
        selected = points[(projected >= low) & (projected <= high)]
        if len(selected) >= minimum:
            centers.append(np.median(selected, axis=0))
    if len(centers) < 4:
        return up, 0.0
    center_points = np.asarray(centers, dtype=np.float64)
    covariance = np.cov(center_points - np.median(center_points, axis=0), rowvar=False)
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    fitted = _unit(eigenvectors[:, int(np.argmax(eigenvalues))], up)
    if float(np.dot(fitted, up)) < 0:
        fitted *= -1
    alignment = float(np.clip(np.dot(fitted, up), -1.0, 1.0))
    if alignment < math.cos(math.radians(50)):
        return up, alignment
    fitted_weight = 0.32 if alignment >= math.cos(math.radians(30)) else 0.18
    reconciled = _unit(fitted * fitted_weight + up * (1 - fitted_weight), up)
    return reconciled, alignment


def _pier_geometry(
    points: np.ndarray,
    *,
    center_hint: np.ndarray,
    preferred_up: np.ndarray,
    preferred_section_axis: np.ndarray,
    preferred_section_cross: np.ndarray,
    minimum_section_axis: float = 0.1,
    minimum_section_cross: float = 0.1,
) -> dict[str, Any]:
    """Estimate an oriented centerline and a collision section for one pier."""
    vertical_axis, axis_alignment = _estimate_column_axis(points, preferred_up)
    section_axis, section_cross = _plane_basis(vertical_axis, preferred_section_axis, preferred_section_cross)
    axial = (points - center_hint) @ vertical_axis
    bottom_offset, top_offset = np.percentile(axial, [1, 99])
    if top_offset - bottom_offset < 0.1:
        bottom_offset, top_offset = float(np.min(axial)), float(np.max(axial))
    center_offset = (bottom_offset + top_offset) / 2
    center = center_hint + vertical_axis * center_offset
    bottom_center = center_hint + vertical_axis * bottom_offset
    top_center = center_hint + vertical_axis * top_offset

    relative = points - center
    section_axis_values = relative @ section_axis
    section_cross_values = relative @ section_cross
    measured_axis = float(np.ptp(np.percentile(section_axis_values, [3, 97])))
    measured_cross = float(np.ptp(np.percentile(section_cross_values, [3, 97])))
    section_axis_size = max(0.1, measured_axis, minimum_section_axis * 0.72)
    section_cross_size = max(0.1, measured_cross, minimum_section_cross * 0.72)
    section_major = max(section_axis_size, section_cross_size)
    section_minor = min(section_axis_size, section_cross_size)
    return {
        "center": _triplet(center),
        "centerline_origin": _triplet(center),
        "vertical_axis": _triplet(vertical_axis),
        "bottom_center": _triplet(bottom_center),
        "top_center": _triplet(top_center),
        # Kept for backward compatibility with saved routes and exports.
        "bottom_y": round(float(bottom_center[1]), 6),
        "top_y": round(float(top_center[1]), 6),
        "height": round(float(top_offset - bottom_offset), 6),
        "section_axis_vector": _triplet(section_axis),
        "section_cross_vector": _triplet(section_cross),
        "section_axis_size": round(float(section_axis_size), 6),
        "section_cross_size": round(float(section_cross_size), 6),
        "section_major": round(float(section_major), 6),
        "section_minor": round(float(section_minor), 6),
        "collision_radius": round(float(math.hypot(section_axis_size, section_cross_size) / 2), 6),
        "axis_alignment": round(axis_alignment, 4),
    }


def _support_peak_bounds(values: np.ndarray) -> tuple[float, float, float, bool]:
    robust_min, robust_max = np.percentile(values, [1, 99])
    span = max(0.1, float(robust_max - robust_min))
    bin_width = float(np.clip(span / 90, 0.25, 0.75))
    bins = np.arange(robust_min, robust_max + bin_width * 1.01, bin_width)
    if len(bins) < 8:
        return float(robust_min), float(robust_max), 0.0, False
    counts, edges = np.histogram(values, bins=bins)
    smoothed = np.convolve(counts.astype(np.float64), np.array([1, 2, 3, 2, 1]) / 9, mode="same")
    centers = (edges[:-1] + edges[1:]) / 2
    left_indexes = np.flatnonzero(centers <= robust_min + span * 0.36)
    right_indexes = np.flatnonzero(centers >= robust_max - span * 0.36)
    if not len(left_indexes) or not len(right_indexes):
        return float(robust_min), float(robust_max), 0.0, False
    left_index = int(left_indexes[int(np.argmax(smoothed[left_indexes]))])
    right_index = int(right_indexes[int(np.argmax(smoothed[right_indexes]))])
    positive = smoothed[smoothed > 0]
    baseline = float(np.median(positive)) if len(positive) else 0.0
    prominence = min(float(smoothed[left_index]), float(smoothed[right_index])) / max(baseline, 1.0)
    detected = centers[right_index] - centers[left_index] >= span * 0.55 and prominence >= 1.25
    if not detected:
        return float(robust_min), float(robust_max), round(prominence, 3), False
    return float(centers[left_index]), float(centers[right_index]), round(prominence, 3), True


def analyze_bridge_structure(positions: np.ndarray) -> dict[str, Any]:
    """Estimate one-span bridge bounds, support lines and the underside surface."""
    points = np.asarray(positions, dtype=np.float64)
    points = points[np.all(np.isfinite(points), axis=1)]
    if len(points) < 30:
        return {
            "status": "insufficient_points",
            "confidence": "low",
            "point_count_used": int(len(points)),
        }

    lower = np.percentile(points, 0.5, axis=0)
    upper = np.percentile(points, 99.5, axis=0)
    trimmed = points[np.all((points >= lower) & (points <= upper), axis=1)]
    if len(trimmed) < 30:
        trimmed = points

    elevation_cut = float(np.percentile(trimmed[:, 1], 55))
    elevated = trimmed[trimmed[:, 1] >= elevation_cut]
    if len(elevated) < max(30, len(trimmed) // 10):
        elevated = trimmed

    upper_horizontal = elevated[:, [0, 2]]
    upper_axis, upper_cross, upper_center = _horizontal_basis(upper_horizontal)
    upper_along = (upper_horizontal - upper_center) @ upper_axis
    upper_across = (upper_horizontal - upper_center) @ upper_cross
    upper_length = float(np.ptp(np.percentile(upper_along, [1, 99])))
    upper_width = float(np.ptp(np.percentile(upper_across, [1, 99])))
    elongated_upper_structure = upper_length / max(upper_width, 0.1) >= 1.35

    support_prominence = 0.0
    support_detected = False
    end_margin = 0.0
    if elongated_upper_structure:
        axis_2d, cross_2d, horizontal_center = upper_axis, upper_cross, upper_center
        projected_axis, projected_cross = upper_along, upper_across
        axis_min, axis_max = np.percentile(projected_axis, [1, 99])
        cross_min, cross_max = np.percentile(projected_cross, [1, 99])
        structure_points = elevated
        method = "elevated_superstructure_pca_and_lower_envelope"
    else:
        # In close-range bridge reconstructions the deck, roadway edges and background
        # can form a nearly square cloud. The lower structural band preserves the
        # longitudinal girders and the two transverse support lines.
        low_cut = float(np.percentile(trimmed[:, 1], 14))
        lower_structure = trimmed[trimmed[:, 1] <= low_cut]
        if len(lower_structure) < max(30, len(trimmed) // 20):
            lower_structure = trimmed
        lower_horizontal = lower_structure[:, [0, 2]]
        axis_2d, cross_2d, horizontal_center = _horizontal_basis(lower_horizontal, robust_iterations=1)
        projected_axis = (lower_horizontal - horizontal_center) @ axis_2d
        projected_cross = (lower_horizontal - horizontal_center) @ cross_2d
        support_min, support_max, support_prominence, support_detected = _support_peak_bounds(projected_axis)
        raw_span = max(0.1, support_max - support_min)
        end_margin = min(0.8, raw_span * 0.035) if support_detected else 0.0
        axis_min, axis_max = support_min + end_margin, support_max - end_margin
        cross_min, cross_max = np.percentile(projected_cross, [3, 97])
        all_horizontal = trimmed[:, [0, 2]]
        all_axis = (all_horizontal - horizontal_center) @ axis_2d
        all_cross = (all_horizontal - horizontal_center) @ cross_2d
        structure_points = trimmed[
            (all_axis >= axis_min)
            & (all_axis <= axis_max)
            & (all_cross >= cross_min)
            & (all_cross <= cross_max)
        ]
        method = "lower_girder_pca_support_bounds_and_surface_envelope"

    length = max(0.1, float(axis_max - axis_min))
    width = max(0.1, float(cross_max - cross_min))
    axis_mid = float((axis_min + axis_max) / 2)
    cross_mid = float((cross_min + cross_max) / 2)
    center_horizontal = horizontal_center + axis_2d * axis_mid + cross_2d * cross_mid

    if len(structure_points) < 30:
        structure_points = elevated
    local_horizontal = structure_points[:, [0, 2]] - center_horizontal
    local_axis = local_horizontal @ axis_2d
    local_cross = local_horizontal @ cross_2d
    axis_vector = np.array([axis_2d[0], 0.0, axis_2d[1]])
    cross_vector = np.array([cross_2d[0], 0.0, cross_2d[1]])

    axis_cells = int(np.clip(math.ceil(length / 2.0), 12, 36))
    cross_cells = int(np.clip(math.ceil(width / 1.5), 8, 24))
    axis_positions = np.linspace(-length / 2, length / 2, axis_cells)
    cross_positions = np.linspace(-width / 2, width / 2, cross_cells)
    surface = np.full((cross_cells, axis_cells), np.nan, dtype=np.float64)
    axis_radius = max(length / max(axis_cells - 1, 1) * 0.75, 0.2)
    cross_radius = max(width / max(cross_cells - 1, 1) * 0.75, 0.2)
    for row, cross_position in enumerate(cross_positions):
        for column, axis_position in enumerate(axis_positions):
            nearby = structure_points[
                (np.abs(local_axis - axis_position) <= axis_radius)
                & (np.abs(local_cross - cross_position) <= cross_radius)
            ]
            if len(nearby) >= 8:
                surface[row, column] = float(np.percentile(nearby[:, 1], 5))
    valid_surface = surface[np.isfinite(surface)]
    underside_y = float(np.median(valid_surface)) if len(valid_surface) else float(np.percentile(structure_points[:, 1], 5))
    surface, valid_ratio = _fill_surface_grid(surface, underside_y)
    surface_limits = np.percentile(surface, [3, 97])
    surface = np.clip(surface, surface_limits[0], surface_limits[1])
    underside_y = float(np.median(surface))
    top_y = float(np.percentile(structure_points[:, 1], 97))
    height = max(0.1, top_y - underside_y)
    offsets = surface - underside_y
    route_center = np.array([center_horizontal[0], (top_y + underside_y) / 2, center_horizontal[1]])
    surface_origin = np.array([center_horizontal[0], underside_y, center_horizontal[1]])

    horizontal_ratio = length / max(width, 0.1)
    confidence = "high" if (
        len(trimmed) >= 100_000
        and valid_ratio >= 0.65
        and (horizontal_ratio >= 1.2 or (support_detected and support_prominence >= 1.5))
    ) else "medium"
    if len(trimmed) < 5_000 or valid_ratio < 0.25:
        confidence = "low"
    return {
        "status": "ready",
        "method": method,
        "confidence": confidence,
        "point_count_used": int(len(trimmed)),
        "axis_vector": _triplet(axis_vector),
        "cross_vector": _triplet(cross_vector),
        "up_vector": [0.0, 1.0, 0.0],
        "underside_normal": [0.0, -1.0, 0.0],
        "route_center": _triplet(route_center),
        "surface_origin": _triplet(surface_origin),
        "oriented_size": _triplet([length, width, height]),
        "robust_bounds_min": _triplet(lower),
        "robust_bounds_max": _triplet(upper),
        "support_lines_detected": support_detected,
        "support_peak_prominence": support_prominence,
        "span_end_margin_m": round(float(end_margin), 3),
        "coverage_axis_bounds": [round(float(-length / 2), 4), round(float(length / 2), 4)],
        "coverage_cross_bounds": [round(float(-width / 2), 4), round(float(width / 2), 4)],
        "surface_profile": {
            "source": "point_cloud_lower_envelope",
            "axis_positions": [round(float(value), 4) for value in axis_positions],
            "cross_positions": [round(float(value), 4) for value in cross_positions],
            "offsets": [[round(float(value), 4) for value in row] for row in offsets],
            "valid_ratio": round(valid_ratio, 3),
        },
    }


def analyze_pier_structure(positions: np.ndarray) -> dict[str, Any]:
    """Estimate the centerline and section of an isolated vertical pier cloud."""
    points = np.asarray(positions, dtype=np.float64)
    points = points[np.all(np.isfinite(points), axis=1)]
    if len(points) < 30:
        return {"status": "insufficient_points", "confidence": "low", "point_count_used": int(len(points))}
    lower = np.percentile(points, 1, axis=0)
    upper = np.percentile(points, 99, axis=0)
    trimmed = points[np.all((points >= lower) & (points <= upper), axis=1)]
    if len(trimmed) < 30:
        trimmed = points
    horizontal = trimmed[:, [0, 2]]
    first, second, center_2d = _horizontal_basis(horizontal, robust_iterations=1)
    radial = np.array([first[0], 0.0, first[1]])
    tangent = np.array([second[0], 0.0, second[1]])
    center_hint = np.array([center_2d[0], float(np.median(trimmed[:, 1])), center_2d[1]])
    geometry = _pier_geometry(
        trimmed,
        center_hint=center_hint,
        preferred_up=np.array([0.0, 1.0, 0.0]),
        preferred_section_axis=radial,
        preferred_section_cross=tangent,
    )
    bottom_center = np.asarray(geometry["bottom_center"], dtype=np.float64)
    vertical_axis = np.asarray(geometry["vertical_axis"], dtype=np.float64)
    height = float(geometry["height"])
    level_count = 12
    occupied_levels = 0
    axial = (trimmed - bottom_center) @ vertical_axis
    edges = np.linspace(0, height, level_count + 1)
    for low, high in zip(edges[:-1], edges[1:]):
        if np.count_nonzero((axial >= low) & (axial <= high)) >= max(5, len(trimmed) // 5000):
            occupied_levels += 1
    continuity = occupied_levels / level_count
    confidence = "high" if len(trimmed) >= 50_000 and continuity >= 0.8 else "medium"
    if len(trimmed) < 2_000 or continuity < 0.5:
        confidence = "low"
    pier_instance = {
        "id": "pier-1",
        "label": "桥墩 1",
        **geometry,
        "vertical_continuity": round(float(continuity), 3),
        "point_count": int(len(trimmed)),
        "confidence": confidence,
    }
    return {
        "analysis_version": 3,
        "status": "ready",
        "structure_type": "pier_column",
        "structure_label": "墩柱",
        "recommended_route_pattern": "pier-orbit",
        "method": "slice_centerline_pca_reconciled_with_cap_normal",
        "confidence": confidence,
        "point_count_used": int(len(trimmed)),
        "axis_vector": geometry["vertical_axis"],
        "cross_vector": geometry["section_axis_vector"],
        "up_vector": geometry["vertical_axis"],
        "underside_normal": geometry["section_cross_vector"],
        "route_center": geometry["center"],
        "surface_origin": geometry["center"],
        # For a pier this tuple means vertical height, section major and section minor.
        "oriented_size": _triplet([height, geometry["section_major"], geometry["section_minor"]]),
        "robust_bounds_min": _triplet(lower),
        "robust_bounds_max": _triplet(upper),
        "vertical_continuity": round(float(continuity), 3),
        "coverage_axis_bounds": [round(float(-height / 2), 4), round(float(height / 2), 4)],
        "coverage_cross_bounds": [round(float(-geometry["section_major"] / 2), 4), round(float(geometry["section_major"] / 2), 4)],
        "pier_instances": [pier_instance],
    }


def _grid_components(active: np.ndarray) -> list[list[tuple[int, int]]]:
    """Return 8-connected occupied cells without adding a scipy dependency."""
    seen = np.zeros_like(active, dtype=bool)
    components: list[list[tuple[int, int]]] = []
    for row, column in zip(*np.where(active)):
        if seen[row, column]:
            continue
        seen[row, column] = True
        pending = [(int(row), int(column))]
        component: list[tuple[int, int]] = []
        while pending:
            current_row, current_column = pending.pop()
            component.append((current_row, current_column))
            for row_offset in (-1, 0, 1):
                for column_offset in (-1, 0, 1):
                    if row_offset == 0 and column_offset == 0:
                        continue
                    neighbor_row = current_row + row_offset
                    neighbor_column = current_column + column_offset
                    if not (
                        0 <= neighbor_row < active.shape[0]
                        and 0 <= neighbor_column < active.shape[1]
                        and active[neighbor_row, neighbor_column]
                        and not seen[neighbor_row, neighbor_column]
                    ):
                        continue
                    seen[neighbor_row, neighbor_column] = True
                    pending.append((neighbor_row, neighbor_column))
        components.append(component)
    return components


def _bridge_deck_start(
    y: np.ndarray,
    along: np.ndarray,
    across: np.ndarray,
    lower_y: float,
    upper_y: float,
    length: float,
    width: float,
) -> float:
    """Find where the compact supports give way to the broad superstructure."""
    edges = np.linspace(lower_y, upper_y, 29)
    broad: list[bool] = []
    for low, high in zip(edges[:-1], edges[1:]):
        selected = (y >= low) & (y < high)
        if np.count_nonzero(selected) < 30:
            broad.append(False)
            continue
        along_extent = float(np.ptp(np.percentile(along[selected], [2, 98])))
        across_extent = float(np.ptp(np.percentile(across[selected], [2, 98])))
        broad.append(along_extent >= length * 0.66 and across_extent >= width * 0.22)
    search_start = lower_y + (upper_y - lower_y) * 0.45
    for index, is_broad in enumerate(broad):
        if edges[index] < search_start or not is_broad:
            continue
        nearby = broad[index:min(len(broad), index + 3)]
        if sum(nearby) >= min(2, len(nearby)):
            return float(edges[index])
    return float(lower_y + (upper_y - lower_y) * 0.64)


def detect_bridge_piers(positions: np.ndarray, bridge: dict[str, Any]) -> list[dict[str, Any]]:
    """Detect compact vertical supports inside a full bridge point cloud.

    Detection is performed only in viewer coordinates and therefore works for every
    source format normalized by ``preprocess_point_cloud``.
    """
    if bridge.get("status") != "ready":
        return []
    points = np.asarray(positions, dtype=np.float64)
    points = points[np.all(np.isfinite(points), axis=1)]
    if len(points) < 100:
        return []

    axis = _unit(np.asarray(bridge.get("axis_vector") or [1, 0, 0], dtype=np.float64), np.array([1.0, 0.0, 0.0]))
    cross_axis = _unit(np.asarray(bridge.get("cross_vector") or [0, 0, 1], dtype=np.float64), np.array([0.0, 0.0, 1.0]))
    route_center = np.asarray(bridge.get("route_center") or [0, 0, 0], dtype=np.float64)
    length, width, _ = [float(value) for value in bridge.get("oriented_size", [0.1, 0.1, 0.1])]
    relative = points - route_center
    along = relative @ axis
    across = relative @ cross_axis
    y = points[:, 1]
    lower_y, upper_y = [float(value) for value in np.percentile(y, [1, 99])]
    vertical_span = max(0.1, upper_y - lower_y)
    band_low = lower_y + vertical_span * 0.18
    band_high = lower_y + vertical_span * 0.62
    axis_limit = length * 0.43
    cross_limit = max(0.75, width * 0.75)
    middle = (
        (y >= band_low)
        & (y <= band_high)
        & (np.abs(along) <= axis_limit)
        & (np.abs(across) <= cross_limit)
    )
    if np.count_nonzero(middle) < 80:
        return []

    bin_size = float(np.clip(min(length, max(width, 0.5)) / 24, 0.18, 0.4))
    along_edges = np.arange(-length / 2, length / 2 + bin_size * 1.01, bin_size)
    across_edges = np.arange(-cross_limit, cross_limit + bin_size * 1.01, bin_size)
    if len(along_edges) < 4 or len(across_edges) < 4:
        return []
    density, _, _ = np.histogram2d(along[middle], across[middle], bins=[along_edges, across_edges])
    occupied = density[density > 0]
    if not len(occupied):
        return []
    density_threshold = max(2.0, float(np.percentile(occupied, 20)) * 0.5)
    components = _grid_components(density >= density_threshold)
    deck_start = _bridge_deck_start(y, along, across, lower_y, upper_y, length, width)
    # Keep the aircraft center clear of both reconstructed ground and deck soffit.
    bottom_y = lower_y + max(0.65, vertical_span * 0.12)
    top_y = deck_start - max(0.95, vertical_span * 0.12)
    if top_y - bottom_y < 0.8:
        bottom_y = band_low
        top_y = band_high

    candidates: list[dict[str, Any]] = []
    for component in components:
        if len(component) < 4:
            continue
        rows = np.asarray([item[0] for item in component], dtype=np.int64)
        columns = np.asarray([item[1] for item in component], dtype=np.int64)
        along_min = float(along_edges[int(rows.min())])
        along_max = float(along_edges[int(rows.max()) + 1])
        across_min = float(across_edges[int(columns.min())])
        across_max = float(across_edges[int(columns.max()) + 1])
        section_along = along_max - along_min
        section_across = across_max - across_min
        if not (0.35 <= section_along <= min(length * 0.28, max(6.0, width * 1.5))):
            continue
        if not (0.3 <= section_across <= max(4.0, width * 0.85)):
            continue
        if max(section_along, section_across) / max(min(section_along, section_across), 0.1) > 4.5:
            continue

        weights = np.asarray([density[row, column] for row, column in component], dtype=np.float64)
        cell_along = np.asarray([(along_edges[row] + along_edges[row + 1]) / 2 for row in rows])
        cell_across = np.asarray([(across_edges[column] + across_edges[column + 1]) / 2 for column in columns])
        center_along = float(np.average(cell_along, weights=weights))
        center_across = float(np.average(cell_across, weights=weights))
        ground_annulus = (
            (np.abs(along - center_along) <= section_along / 2 + 4.5)
            & (np.abs(across - center_across) <= section_across / 2 + 4.5)
            & (
                (np.abs(along - center_along) >= section_along / 2 + 0.45)
                | (np.abs(across - center_across) >= section_across / 2 + 0.45)
            )
            & (y <= band_low)
        )
        local_ground_y = float(np.percentile(y[ground_annulus], 95)) if np.count_nonzero(ground_annulus) >= 30 else lower_y
        local_bottom_y = max(bottom_y, local_ground_y + 1.0)
        local_top_y = top_y
        if local_top_y - local_bottom_y < 0.8:
            local_bottom_y = bottom_y
            local_top_y = top_y
        local = (
            (along >= along_min - bin_size)
            & (along <= along_max + bin_size)
            & (across >= across_min - bin_size)
            & (across <= across_max + bin_size)
            & (y >= local_bottom_y)
            & (y <= local_top_y)
        )
        local_count = int(np.count_nonzero(local))
        if local_count < max(40, len(points) // 20_000):
            continue
        levels = np.linspace(local_bottom_y, local_top_y, 13)
        minimum_per_level = max(3, local_count // 500)
        occupied_levels = sum(
            np.count_nonzero(local & (y >= low) & (y <= high)) >= minimum_per_level
            for low, high in zip(levels[:-1], levels[1:])
        )
        continuity = occupied_levels / 12
        if continuity < 0.5:
            continue

        horizontal_center = route_center + axis * center_along + cross_axis * center_across
        center_hint = np.array([horizontal_center[0], (local_bottom_y + local_top_y) / 2, horizontal_center[2]])
        geometry = _pier_geometry(
            points[local],
            center_hint=center_hint,
            preferred_up=np.asarray(bridge.get("up_vector") or [0, 1, 0], dtype=np.float64),
            preferred_section_axis=axis,
            preferred_section_cross=cross_axis,
            minimum_section_axis=section_along,
            minimum_section_cross=section_across,
        )
        confidence = "high" if continuity >= 0.8 and local_count >= 500 else "medium"
        if continuity < 0.65:
            confidence = "low"
        candidates.append({
            "id": "",
            "label": "",
            **geometry,
            "vertical_continuity": round(float(continuity), 3),
            "point_count": local_count,
            "confidence": confidence,
            "axis_position": round(center_along, 6),
            "ground_surface_y": round(local_ground_y, 6),
            "deck_underside_y": round(deck_start, 6),
        })

    candidates.sort(key=lambda item: float(item["axis_position"]))
    merged: list[dict[str, Any]] = []
    for candidate in candidates:
        if merged and float(candidate["axis_position"]) - float(merged[-1]["axis_position"]) < bin_size * 2:
            if int(candidate["point_count"]) > int(merged[-1]["point_count"]):
                merged[-1] = candidate
            continue
        merged.append(candidate)
    for index, candidate in enumerate(merged, start=1):
        candidate["id"] = f"pier-{index}"
        candidate["label"] = f"桥墩 {index}"
    return merged


def analyze_point_cloud_structure(positions: np.ndarray) -> dict[str, Any]:
    """Choose a conservative route geometry without disturbing bridge-underside planning."""
    points = np.asarray(positions, dtype=np.float64)
    points = points[np.all(np.isfinite(points), axis=1)]
    if len(points) < 30:
        return {"status": "insufficient_points", "confidence": "low", "point_count_used": int(len(points))}
    lower, upper = np.percentile(points, [1, 99], axis=0)
    vertical_height = max(0.1, float(upper[1] - lower[1]))
    horizontal = points[:, [0, 2]]
    axis, cross_axis, center = _horizontal_basis(horizontal, robust_iterations=1)
    relative = horizontal - center
    major = float(np.ptp(np.percentile(relative @ axis, [1, 99])))
    minor = float(np.ptp(np.percentile(relative @ cross_axis, [1, 99])))
    horizontal_major = max(major, minor, 0.1)
    horizontal_minor = max(min(major, minor), 0.1)
    verticality = vertical_height / horizontal_major
    compact_section = horizontal_major / horizontal_minor <= 3.5
    if vertical_height >= 2.0 and verticality >= 1.15 and compact_section:
        return analyze_pier_structure(points)
    bridge = analyze_bridge_structure(points)
    if bridge.get("status") == "ready":
        bridge["analysis_version"] = 3
        bridge["structure_type"] = "bridge_underside"
        bridge["structure_label"] = "桥跨梁底"
        bridge["recommended_route_pattern"] = "longitudinal"
        bridge["verticality_score"] = round(verticality, 3)
        bridge["pier_instances"] = detect_bridge_piers(points, bridge)
        bridge["pier_count"] = len(bridge["pier_instances"])
    return bridge


def _point_colors(chunk: Any, count: int, elevations: np.ndarray, minimum: float, maximum: float) -> np.ndarray:
    dimensions = {str(name).lower() for name in chunk.point_format.dimension_names}
    if {"red", "green", "blue"}.issubset(dimensions):
        colors = np.column_stack((chunk.red, chunk.green, chunk.blue)).astype(np.float64, copy=False)
        if colors.size and float(np.nanmax(colors)) > 255:
            colors /= 257.0
        return np.clip(colors, 0, 255).astype(np.uint8)

    span = max(maximum - minimum, 1e-9)
    normalized = np.clip((elevations - minimum) / span, 0.0, 1.0)
    # A restrained elevation palette remains legible on both light and dark viewers.
    red = 35 + normalized * 190
    green = 105 + np.sin(normalized * math.pi) * 105
    blue = 165 - normalized * 105
    return np.column_stack((red, green, blue)).reshape(count, 3).astype(np.uint8)


def _write_binary_ply(path: Path, positions: np.ndarray, colors: np.ndarray) -> None:
    vertex_count = int(len(positions))
    header = (
        "ply\n"
        "format binary_little_endian 1.0\n"
        "comment BridgeGuard sampled preview; original LAS/LAZ is preserved\n"
        f"element vertex {vertex_count}\n"
        "property float x\n"
        "property float y\n"
        "property float z\n"
        "property uchar red\n"
        "property uchar green\n"
        "property uchar blue\n"
        "end_header\n"
    ).encode("ascii")
    vertices = np.empty(
        vertex_count,
        dtype=[("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("red", "u1"), ("green", "u1"), ("blue", "u1")],
    )
    vertices["x"], vertices["y"], vertices["z"] = positions.T
    vertices["red"], vertices["green"], vertices["blue"] = colors.T
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    with temporary.open("wb") as output:
        output.write(header)
        vertices.tofile(output)
    temporary.replace(path)


def _preprocess_las_file(path: Path, preview_path: Path | None = None, max_preview_points: int = 750_000) -> tuple[dict[str, Any], Path]:
    """Read LAS/LAZ metadata and write a centered, sampled PLY browser preview."""
    laspy = _load_laspy()
    preview = preview_path or path.with_name(f"{path.stem}_preview.ply")
    try:
        with laspy.open(path) as reader:
            header = reader.header
            point_count = int(header.point_count)
            if point_count <= 0:
                raise ValueError("点云文件中没有可用点")
            minimum = np.asarray(header.mins, dtype=np.float64)
            maximum = np.asarray(header.maxs, dtype=np.float64)
            center = (minimum + maximum) / 2.0
            stride = max(1, math.ceil(point_count / max(1, max_preview_points)))
            positions: list[np.ndarray] = []
            colors: list[np.ndarray] = []
            global_offset = 0
            has_rgb = {"red", "green", "blue"}.issubset(
                {str(name).lower() for name in header.point_format.dimension_names}
            )
            for chunk in reader.chunk_iterator(1_000_000):
                indexes = np.arange(len(chunk), dtype=np.int64)
                keep = ((indexes + global_offset) % stride) == 0
                global_offset += len(chunk)
                if not np.any(keep):
                    continue
                x = np.asarray(chunk.x)[keep]
                y = np.asarray(chunk.y)[keep]
                z = np.asarray(chunk.z)[keep]
                sampled_positions = np.column_stack((x, y, z)) - center
                positions.append(_viewer_coordinates(sampled_positions).astype(np.float32))
                selected_chunk = chunk[keep]
                colors.append(_point_colors(selected_chunk, len(sampled_positions), z, minimum[2], maximum[2]))

            preview_positions = np.concatenate(positions, axis=0)
            preview_colors = np.concatenate(colors, axis=0)
            if len(preview_positions) > max_preview_points:
                preview_positions = preview_positions[:max_preview_points]
                preview_colors = preview_colors[:max_preview_points]

            try:
                crs = header.parse_crs()
                crs_wkt = crs.to_wkt() if crs else ""
                epsg = crs.to_epsg() if crs else None
            except Exception:
                crs_wkt = ""
                epsg = None
            metadata = {
                "format": path.suffix.lower().lstrip(".").upper(),
                "point_count": point_count,
                "preview_point_count": int(len(preview_positions)),
                "preview_centered": True,
                "has_rgb": has_rgb,
                "bounds_min": _triplet(minimum),
                "bounds_max": _triplet(maximum),
                "center": _triplet(center),
                "size": _triplet(maximum - minimum),
                "viewer_size": _triplet([(maximum - minimum)[0], (maximum - minimum)[2], (maximum - minimum)[1]]),
                "viewer_transform": "x,z,-y",
                "scales": _triplet(header.scales),
                "offsets": _triplet(header.offsets),
                "crs_wkt": crs_wkt,
                "epsg": epsg,
                "structure_analysis": analyze_point_cloud_structure(preview_positions),
            }
    except PointCloudDependencyError:
        raise
    except Exception as exc:
        message = str(exc)
        if path.suffix.lower() == ".laz" and "laz" in message.lower():
            raise PointCloudDependencyError("LAZ 解压依赖不可用，请安装 lazrs 后重启服务") from exc
        raise ValueError(f"无法解析点云文件：{message}") from exc

    _write_binary_ply(preview, preview_positions, preview_colors)
    return metadata, preview


def _sample_indexes(count: int, maximum: int) -> np.ndarray:
    if count <= maximum:
        return np.arange(count, dtype=np.int64)
    return np.linspace(0, count - 1, maximum, dtype=np.int64)


def _normalize_colors(values: np.ndarray | None, count: int) -> np.ndarray:
    if values is None or len(values) != count:
        return np.empty((0, 3), dtype=np.uint8)
    colors = np.asarray(values, dtype=np.float64)
    if colors.ndim != 2 or colors.shape[1] < 3:
        return np.empty((0, 3), dtype=np.uint8)
    colors = colors[:, :3]
    finite = colors[np.isfinite(colors)]
    if finite.size and float(np.max(finite)) > 255:
        colors /= 257.0 if float(np.max(finite)) <= 65535 else max(float(np.max(finite)) / 255, 1)
    return np.clip(np.nan_to_num(colors), 0, 255).astype(np.uint8)


def _read_ply(path: Path) -> tuple[np.ndarray, np.ndarray | None, int]:
    PlyData = _load_plyfile()
    ply = PlyData.read(str(path), mmap="r")
    if "vertex" not in ply:
        raise ValueError("PLY 文件中没有 vertex 点数据")
    vertex = ply["vertex"].data
    names = {str(name).lower(): str(name) for name in (vertex.dtype.names or [])}
    if not {"x", "y", "z"}.issubset(names):
        raise ValueError("PLY 文件缺少 x、y、z 坐标字段")
    positions = np.column_stack((vertex[names["x"]], vertex[names["y"]], vertex[names["z"]])).astype(np.float64)
    color_names = next(
        (triple for triple in (("red", "green", "blue"), ("r", "g", "b")) if set(triple).issubset(names)),
        None,
    )
    colors = np.column_stack([vertex[names[name]] for name in color_names]) if color_names else None
    return positions, colors, len(vertex)


def _pcd_dtype(fields: list[str], sizes: list[int], types: list[str], counts: list[int]) -> np.dtype:
    type_map = {
        ("F", 4): "<f4", ("F", 8): "<f8",
        ("I", 1): "i1", ("I", 2): "<i2", ("I", 4): "<i4", ("I", 8): "<i8",
        ("U", 1): "u1", ("U", 2): "<u2", ("U", 4): "<u4", ("U", 8): "<u8",
    }
    description: list[Any] = []
    for field, size, kind, count in zip(fields, sizes, types, counts):
        code = type_map.get((kind.upper(), size))
        if not code:
            raise ValueError(f"PCD 字段 {field} 使用了暂不支持的数据类型 {kind}{size}")
        description.append((field, code) if count == 1 else (field, code, (count,)))
    return np.dtype(description)


def _read_pcd(path: Path) -> tuple[np.ndarray, np.ndarray | None, int]:
    header: dict[str, list[str]] = {}
    with path.open("rb") as source:
        while True:
            raw = source.readline()
            if not raw:
                raise ValueError("PCD 文件缺少 DATA 头")
            line = raw.decode("ascii", errors="ignore").strip()
            if not line or line.startswith("#"):
                continue
            key, *values = line.split()
            header[key.upper()] = values
            if key.upper() == "DATA":
                break
        fields = header.get("FIELDS") or header.get("FIELD") or []
        if not {"x", "y", "z"}.issubset({field.lower() for field in fields}):
            raise ValueError("PCD 文件缺少 x、y、z 坐标字段")
        points = int((header.get("POINTS") or [header.get("WIDTH", ["0"])[0]])[0])
        sizes = [int(value) for value in (header.get("SIZE") or ["4"] * len(fields))]
        types = header.get("TYPE") or ["F"] * len(fields)
        counts = [int(value) for value in (header.get("COUNT") or ["1"] * len(fields))]
        data_mode = (header.get("DATA") or ["ascii"])[0].lower()
        dtype = _pcd_dtype(fields, sizes, types, counts)
        if data_mode == "ascii":
            matrix = np.loadtxt(source, dtype=np.float64, ndmin=2)
            offsets = np.cumsum([0, *counts[:-1]])
            index = {field.lower(): int(offset) for field, offset in zip(fields, offsets)}
            positions = matrix[:, [index["x"], index["y"], index["z"]]]
            colors = matrix[:, [index["r"], index["g"], index["b"]]] if {"r", "g", "b"}.issubset(index) else None
            return positions, colors, len(matrix)
        if data_mode == "binary_compressed":
            raise ValueError("暂不支持 binary_compressed PCD，请在建模软件中另存为 binary 或 ascii PCD")
        if data_mode != "binary":
            raise ValueError(f"不支持的 PCD DATA 类型：{data_mode}")
        records = np.fromfile(source, dtype=dtype, count=points if points > 0 else -1)
        lookup = {name.lower(): name for name in (records.dtype.names or [])}
        positions = np.column_stack((records[lookup["x"]], records[lookup["y"]], records[lookup["z"]])).astype(np.float64)
        colors = np.column_stack((records[lookup["r"]], records[lookup["g"]], records[lookup["b"]])) if {"r", "g", "b"}.issubset(lookup) else None
        if colors is None and "rgb" in lookup:
            packed_source = np.asarray(records[lookup["rgb"]])
            packed = packed_source.view(np.uint32) if packed_source.dtype.kind == "f" and packed_source.dtype.itemsize == 4 else packed_source.astype(np.uint32)
            colors = np.column_stack(((packed >> 16) & 255, (packed >> 8) & 255, packed & 255))
        return positions, colors, len(records)


def _read_text_cloud(path: Path, max_points: int) -> tuple[np.ndarray, np.ndarray | None, int]:
    positions: list[list[float]] = []
    colors: list[list[float] | None] = []
    count = 0
    rng = np.random.default_rng(20260822)
    with path.open("r", encoding="utf-8-sig", errors="ignore") as source:
        for raw in source:
            line = raw.strip()
            if not line or line.startswith(("#", "//")):
                continue
            parts = [part for part in re.split(r"[\s,;]+", line) if part]
            if len(parts) < 3:
                continue
            try:
                values = [float(value) for value in parts]
            except ValueError:
                continue
            if len(values) == 1:
                continue
            point = values[:3]
            if not all(math.isfinite(value) for value in point):
                continue
            color = values[-3:] if len(values) >= 6 and all(0 <= value <= 65535 for value in values[-3:]) else None
            count += 1
            if len(positions) < max_points:
                positions.append(point)
                colors.append(color)
                continue
            replacement = int(rng.integers(0, count))
            if replacement < max_points:
                positions[replacement] = point
                colors[replacement] = color
    if not positions:
        raise ValueError("文本点云中没有识别到有效的 x、y、z 坐标")
    color_array = None
    if colors and sum(item is not None for item in colors) >= len(colors) * 0.8:
        color_array = np.asarray([item if item is not None else [160, 175, 180] for item in colors])
    return np.asarray(positions, dtype=np.float64), color_array, count


def _read_ptx(path: Path, max_points: int) -> tuple[np.ndarray, np.ndarray | None, int]:
    """Read one or more Leica-style PTX scans while skipping each scan header."""
    positions: list[list[float]] = []
    colors: list[list[float] | None] = []
    count = 0
    rng = np.random.default_rng(20260822)

    def keep(point: list[float], color: list[float] | None) -> None:
        nonlocal count
        count += 1
        if len(positions) < max_points:
            positions.append(point)
            colors.append(color)
            return
        replacement = int(rng.integers(0, count))
        if replacement < max_points:
            positions[replacement] = point
            colors[replacement] = color

    with path.open("r", encoding="utf-8-sig", errors="ignore") as source:
        def next_nonempty() -> str | None:
            for raw in source:
                line = raw.strip()
                if line:
                    return line
            return None

        while True:
            columns_line = next_nonempty()
            if columns_line is None:
                break
            rows_line = next_nonempty()
            try:
                columns = int(float(columns_line))
                rows = int(float(rows_line or "0"))
            except ValueError as exc:
                raise ValueError("PTX 扫描头中的行列数无效") from exc
            if columns <= 0 or rows <= 0:
                raise ValueError("PTX 扫描头中的行列数必须大于 0")
            for _ in range(8):
                if next_nonempty() is None:
                    raise ValueError("PTX 扫描头不完整")
            for _ in range(columns * rows):
                line = next_nonempty()
                if line is None:
                    raise ValueError("PTX 点数据数量少于扫描头声明值")
                try:
                    values = [float(value) for value in line.replace(",", " ").split()]
                except ValueError:
                    continue
                if len(values) < 3 or not all(math.isfinite(value) for value in values[:3]):
                    continue
                color = values[-3:] if len(values) >= 6 and all(0 <= value <= 65535 for value in values[-3:]) else None
                keep(values[:3], color)
    if not positions:
        raise ValueError("PTX 文件中没有识别到有效点")
    color_array = None
    if colors and sum(item is not None for item in colors) >= len(colors) * 0.8:
        color_array = np.asarray([item if item is not None else [160, 175, 180] for item in colors])
    return np.asarray(positions, dtype=np.float64), color_array, count


def _read_e57(path: Path) -> tuple[np.ndarray, np.ndarray | None, int]:
    pye57 = _load_pye57()
    source = pye57.E57(str(path))
    position_parts: list[np.ndarray] = []
    color_parts: list[np.ndarray] = []
    color_complete = True
    for scan_index in range(source.scan_count):
        scan = source.read_scan_raw(scan_index)
        position_parts.append(np.column_stack((scan["cartesianX"], scan["cartesianY"], scan["cartesianZ"])))
        if {"colorRed", "colorGreen", "colorBlue"}.issubset(scan):
            color_parts.append(np.column_stack((scan["colorRed"], scan["colorGreen"], scan["colorBlue"])))
        else:
            color_complete = False
    if not position_parts:
        raise ValueError("E57 文件中没有可用扫描点")
    positions = np.concatenate(position_parts, axis=0).astype(np.float64)
    colors = np.concatenate(color_parts, axis=0) if color_complete and color_parts else None
    return positions, colors, len(positions)


def _preprocess_generic_cloud(path: Path, preview_path: Path | None, max_preview_points: int) -> tuple[dict[str, Any], Path]:
    extension = path.suffix.lower()
    if extension == ".ply":
        positions, colors, point_count = _read_ply(path)
    elif extension == ".pcd":
        positions, colors, point_count = _read_pcd(path)
    elif extension == ".e57":
        positions, colors, point_count = _read_e57(path)
    elif extension == ".ptx":
        positions, colors, point_count = _read_ptx(path, max_preview_points)
    else:
        positions, colors, point_count = _read_text_cloud(path, max_preview_points)
    positions = np.asarray(positions, dtype=np.float64)
    finite = np.all(np.isfinite(positions), axis=1)
    positions = positions[finite]
    if colors is not None and len(colors) == len(finite):
        colors = np.asarray(colors)[finite]
    if not len(positions):
        raise ValueError("点云文件中没有可用点")
    minimum = np.min(positions, axis=0)
    maximum = np.max(positions, axis=0)
    center = (minimum + maximum) / 2
    indexes = _sample_indexes(len(positions), max_preview_points)
    sampled_source = positions[indexes]
    sampled_positions = _viewer_coordinates(sampled_source - center).astype(np.float32)
    normalized_colors = _normalize_colors(np.asarray(colors)[indexes] if colors is not None else None, len(indexes))
    has_rgb = bool(len(normalized_colors))
    if not has_rgb:
        elevations = sampled_source[:, 2]
        span = max(float(maximum[2] - minimum[2]), 1e-9)
        normalized = np.clip((elevations - minimum[2]) / span, 0, 1)
        normalized_colors = np.column_stack((35 + normalized * 190, 105 + np.sin(normalized * math.pi) * 105, 165 - normalized * 105)).astype(np.uint8)
    preview = preview_path or path.with_name(f"{path.stem}_preview.ply")
    _write_binary_ply(preview, sampled_positions, normalized_colors)
    metadata = {
        "format": extension.lstrip(".").upper(),
        "point_count": int(point_count),
        "preview_point_count": int(len(sampled_positions)),
        "preview_centered": True,
        "has_rgb": has_rgb,
        "bounds_min": _triplet(minimum),
        "bounds_max": _triplet(maximum),
        "center": _triplet(center),
        "size": _triplet(maximum - minimum),
        "viewer_size": _triplet([(maximum - minimum)[0], (maximum - minimum)[2], (maximum - minimum)[1]]),
        "viewer_transform": "x,z,-y",
        "crs_wkt": "",
        "epsg": None,
        "structure_analysis": analyze_point_cloud_structure(sampled_positions),
    }
    return metadata, preview


def preprocess_point_cloud(path: Path, preview_path: Path | None = None, max_preview_points: int = 750_000) -> tuple[dict[str, Any], Path]:
    """Normalize common survey point-cloud formats into a sampled browser PLY."""
    extension = path.suffix.lower()
    if extension not in POINT_CLOUD_EXTENSIONS:
        raise ValueError(f"不支持的点云格式：{extension or '无扩展名'}")
    if extension in {".las", ".laz"}:
        return _preprocess_las_file(path, preview_path, max_preview_points)
    try:
        return _preprocess_generic_cloud(path, preview_path, max_preview_points)
    except PointCloudDependencyError:
        raise
    except ValueError:
        raise
    except Exception as exc:
        raise ValueError(f"无法解析 {extension.lstrip('.').upper()} 点云文件：{exc}") from exc


def preprocess_las(path: Path, preview_path: Path | None = None, max_preview_points: int = 750_000) -> tuple[dict[str, Any], Path]:
    """Backward-compatible LAS/LAZ entry point used by existing integrations."""
    return _preprocess_las_file(path, preview_path, max_preview_points)
