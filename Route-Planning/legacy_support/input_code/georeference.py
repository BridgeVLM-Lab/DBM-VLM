from __future__ import annotations

import math
import re
from pathlib import Path
from typing import Any

import numpy as np
from PIL import ExifTags, Image

from . import storage


EARTH_LAT_M = 110_540.0
GPS_IFD_TAG = 34853


def _float(value: Any, default: float = 0.0) -> float:
    try:
        if isinstance(value, tuple) and len(value) == 2 and value[1]:
            return float(value[0]) / float(value[1])
        return float(value)
    except (TypeError, ValueError, ZeroDivisionError):
        return default


def _dms(values: Any, reference: Any) -> float | None:
    try:
        degrees, minutes, seconds = [_float(value) for value in list(values)[:3]]
    except (TypeError, ValueError):
        return None
    result = degrees + minutes / 60.0 + seconds / 3600.0
    if str(reference or "").upper() in {"S", "W"}:
        result *= -1
    return result


def _xmp_value(text: str, name: str) -> str:
    patterns = (
        rf"(?:[\w-]+:)?{re.escape(name)}\s*=\s*[\"']([^\"']+)[\"']",
        rf"<(?:[\w-]+:)?{re.escape(name)}[^>]*>([^<]+)</",
    )
    for pattern in patterns:
        match = re.search(pattern, text, re.IGNORECASE)
        if match:
            return match.group(1).strip()
    return ""


def _coordinate_text(value: str) -> float | None:
    if not value:
        return None
    decimal = re.search(r"[-+]?\d+(?:\.\d+)?", value)
    if not decimal:
        return None
    numbers = [float(item) for item in re.findall(r"[-+]?\d+(?:\.\d+)?", value)]
    if len(numbers) >= 3:
        result = abs(numbers[0]) + numbers[1] / 60 + numbers[2] / 3600
        if numbers[0] < 0 or value.strip().upper().endswith(("S", "W")):
            result *= -1
        return result
    result = numbers[0]
    if value.strip().upper().endswith(("S", "W")):
        result = -abs(result)
    return result


def read_image_geolocation(path: Path) -> dict[str, Any] | None:
    latitude: float | None = None
    longitude: float | None = None
    altitude: float | None = None
    try:
        with Image.open(path) as image:
            exif = image.getexif()
            gps = exif.get_ifd(GPS_IFD_TAG) if exif else {}
            if gps:
                named = {ExifTags.GPSTAGS.get(key, key): value for key, value in gps.items()}
                latitude = _dms(named.get("GPSLatitude"), named.get("GPSLatitudeRef"))
                longitude = _dms(named.get("GPSLongitude"), named.get("GPSLongitudeRef"))
                if named.get("GPSAltitude") is not None:
                    altitude = _float(named.get("GPSAltitude"))
                    if int(_float(named.get("GPSAltitudeRef"))) == 1:
                        altitude *= -1
    except (OSError, ValueError, TypeError):
        pass

    xmp_text = ""
    try:
        with path.open("rb") as source:
            xmp_text = source.read(2 * 1024 * 1024).decode("utf-8", errors="ignore")
    except OSError:
        pass
    xmp_latitude = _coordinate_text(_xmp_value(xmp_text, "GpsLatitude"))
    xmp_longitude = _coordinate_text(_xmp_value(xmp_text, "GpsLongitude"))
    xmp_altitude = _coordinate_text(_xmp_value(xmp_text, "AbsoluteAltitude"))
    latitude = latitude if latitude is not None else xmp_latitude
    longitude = longitude if longitude is not None else xmp_longitude
    altitude = xmp_altitude if xmp_altitude is not None else altitude
    if latitude is None or longitude is None or altitude is None:
        return None
    if not (-90 <= latitude <= 90 and -180 <= longitude <= 180):
        return None

    rtk_flag = _xmp_value(xmp_text, "RtkFlag")
    rtk_std = {
        "latitude": _float(_xmp_value(xmp_text, "RtkStdLat"), -1),
        "longitude": _float(_xmp_value(xmp_text, "RtkStdLon"), -1),
        "height": _float(_xmp_value(xmp_text, "RtkStdHgt"), -1),
    }
    rtk_confirmed = rtk_flag not in {"", "0", "None", "none"} or (
        0 <= rtk_std["latitude"] < 0.2 and 0 <= rtk_std["longitude"] < 0.2
    )
    return {
        "latitude": latitude,
        "longitude": longitude,
        "altitude": altitude,
        "rtk_confirmed": rtk_confirmed,
        "rtk_flag": rtk_flag,
        "rtk_std": rtk_std,
        "source": "EXIF/XMP",
    }


def _rotation_matrix(rotation_degrees: list[float]) -> np.ndarray:
    x, y, z = [math.radians(_float(value)) for value in (rotation_degrees + [0, 0, 0])[:3]]
    rx = np.array([[1, 0, 0], [0, math.cos(x), -math.sin(x)], [0, math.sin(x), math.cos(x)]])
    ry = np.array([[math.cos(y), 0, math.sin(y)], [0, 1, 0], [-math.sin(y), 0, math.cos(y)]])
    rz = np.array([[math.cos(z), -math.sin(z), 0], [math.sin(z), math.cos(z), 0], [0, 0, 1]])
    return rz @ ry @ rx


def _aligned_camera_position(
    camera: dict[str, Any],
    model_center: list[float],
    alignment: dict[str, Any],
    viewer_transform: str = "",
) -> tuple[float, float, float]:
    point = np.array([
        _float(camera.get("x")) - model_center[0],
        _float(camera.get("y")) - model_center[1],
        _float(camera.get("z")) - model_center[2],
    ])
    if viewer_transform == "x,z,-y":
        point = np.array([point[0], point[2], -point[1]])
    scale = max(0.000001, _float(alignment.get("scale"), 1))
    rotation = _rotation_matrix(list(alignment.get("rotation") or []))
    translation = np.array([_float(value) for value in (list(alignment.get("translation") or []) + [0, 0, 0])[:3]])
    result = rotation @ (point * scale) + translation
    return float(result[0]), float(result[1]), float(result[2])


def collect_project_matches(
    project: dict[str, Any],
    model_center: list[float],
    viewer_transform: str = "",
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    images = {str(item.get("id")): item for item in project.get("images", [])}
    alignment = project.get("camera_alignment") or {}
    matches: list[dict[str, Any]] = []
    counts = {"posed_cameras": 0, "linked_images": 0, "geotagged_images": 0, "rtk_images": 0}
    cache: dict[str, dict[str, Any] | None] = {}
    for camera in project.get("camera_positions", []):
        if camera.get("has_pose") is False or any(camera.get(axis) is None for axis in ("x", "y", "z")):
            continue
        counts["posed_cameras"] += 1
        image = images.get(str(camera.get("image_id") or ""))
        geo: dict[str, Any] | None = None
        if image:
            counts["linked_images"] += 1
            relative_path = str(image.get("relative_path") or "")
            if relative_path:
                if relative_path not in cache:
                    source = storage.data_path(relative_path)
                    cache[relative_path] = read_image_geolocation(source) if source.exists() else None
                geo = cache[relative_path]
        if geo is None and camera.get("latitude") is not None and camera.get("longitude") is not None and camera.get("altitude") is not None:
            geo = {
                "latitude": _float(camera.get("latitude")),
                "longitude": _float(camera.get("longitude")),
                "altitude": _float(camera.get("altitude")),
                "rtk_confirmed": bool(camera.get("rtk_confirmed")),
                "rtk_flag": "camera-file",
                "rtk_std": {},
                "source": "Camera file",
            }
        if not geo:
            continue
        counts["geotagged_images"] += 1
        if geo.get("rtk_confirmed"):
            counts["rtk_images"] += 1
        local = _aligned_camera_position(camera, model_center, alignment, viewer_transform)
        matches.append({
            "name": str((image or {}).get("original_name") or camera.get("label") or ""),
            "local": local,
            **geo,
        })
    return matches, counts


def fit_georeference(matches: list[dict[str, Any]]) -> dict[str, Any]:
    if len(matches) < 3:
        raise ValueError("至少需要 3 张同时具有 Camera 位姿和经纬高程的照片")
    original_match_count = len(matches)
    latitude_median = float(np.median([item["latitude"] for item in matches]))
    longitude_median = float(np.median([item["longitude"] for item in matches]))
    longitude_scale_at_median = 111_320.0 * max(0.05, math.cos(math.radians(latitude_median)))
    geographic_distances = np.array([
        math.hypot(
            (item["latitude"] - latitude_median) * EARTH_LAT_M,
            (item["longitude"] - longitude_median) * longitude_scale_at_median,
        )
        for item in matches
    ])
    distance_median = float(np.median(geographic_distances))
    distance_mad = float(np.median(np.abs(geographic_distances - distance_median)))
    geographic_threshold = max(500.0, distance_median + 8 * max(distance_mad, 1.0))
    geographic_inliers = geographic_distances <= geographic_threshold
    discarded_geographic_outliers = int((~geographic_inliers).sum())
    if int(geographic_inliers.sum()) >= 3:
        matches = [item for item, keep in zip(matches, geographic_inliers) if keep]

    reference_latitude = float(np.mean([item["latitude"] for item in matches]))
    reference_longitude = float(np.mean([item["longitude"] for item in matches]))
    longitude_scale = 111_320.0 * max(0.05, math.cos(math.radians(reference_latitude)))
    local = np.array([item["local"] for item in matches], dtype=float)
    east = np.array([(item["longitude"] - reference_longitude) * longitude_scale for item in matches])
    north = np.array([(item["latitude"] - reference_latitude) * EARTH_LAT_M for item in matches])

    def solve(indices: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        rows: list[list[float]] = []
        values: list[float] = []
        for index in indices:
            x, _, z = local[index]
            # Three.js uses a right-handed Y-up frame, so its +Z axis points
            # opposite geographic north when +X points east. Fit the required
            # XZ-to-ENU reflection together with scale and heading.
            rows.extend(([x, z, 1, 0], [-z, x, 0, 1]))
            values.extend((east[index], north[index]))
        parameters, *_ = np.linalg.lstsq(np.asarray(rows), np.asarray(values), rcond=None)
        a, b, translate_east, translate_north = parameters
        predicted = np.column_stack((
            a * local[:, 0] + b * local[:, 2] + translate_east,
            b * local[:, 0] - a * local[:, 2] + translate_north,
        ))
        residuals = np.linalg.norm(predicted - np.column_stack((east, north)), axis=1)
        return parameters, residuals

    indices = np.arange(len(matches))
    parameters, residuals = solve(indices)
    median = float(np.median(residuals))
    mad = float(np.median(np.abs(residuals - median)))
    threshold = max(0.5, median + 3 * max(mad, 0.05))
    inliers = np.flatnonzero(residuals <= threshold)
    if len(inliers) >= 3 and len(inliers) < len(matches):
        parameters, residuals = solve(inliers)
    else:
        inliers = indices

    a, b, translate_east, translate_north = [float(value) for value in parameters]
    scale = math.hypot(a, b)
    if not math.isfinite(scale) or scale <= 0:
        raise ValueError("Camera 位姿分布不足，无法求解模型比例和方向")
    heading = math.degrees(math.atan2(b, a)) % 360
    origin_latitude = reference_latitude + translate_north / EARTH_LAT_M
    origin_longitude = reference_longitude + translate_east / longitude_scale
    altitudes = np.array([item["altitude"] for item in matches], dtype=float)
    vertical_origins = altitudes - scale * local[:, 1]
    origin_altitude = float(np.median(vertical_origins[inliers]))
    vertical_residuals = np.abs(origin_altitude + scale * local[:, 1] - altitudes)
    horizontal_rmse = float(math.sqrt(np.mean(np.square(residuals[inliers]))))
    vertical_rmse = float(math.sqrt(np.mean(np.square(vertical_residuals[inliers]))))
    rtk_count = sum(bool(matches[index].get("rtk_confirmed")) for index in inliers)

    warnings: list[str] = []
    if discarded_geographic_outliers:
        warnings.append(f"已自动排除 {discarded_geographic_outliers} 张明显异常的照片坐标")
    if rtk_count < 3:
        warnings.append("照片包含地理坐标，但未确认至少 3 张为 RTK 固定解")
    if horizontal_rmse > 1:
        warnings.append("水平拟合误差大于 1 m，请检查 Camera 文件、照片名称和相机组配准")
    if vertical_rmse > 1.5:
        warnings.append("高程拟合误差较大，请确认照片高程基准是否一致")
    if not 0.001 <= scale <= 1000:
        warnings.append("求得的模型比例异常，请检查 GLB 与 Camera 是否来自同一次建模")
    confidence = "high" if len(inliers) >= 6 and rtk_count >= 3 and horizontal_rmse <= 0.3 and vertical_rmse <= 0.5 else "medium"
    if horizontal_rmse > 2 or vertical_rmse > 3 or rtk_count == 0:
        confidence = "low"
    return {
        "origin_latitude": round(origin_latitude, 9),
        "origin_longitude": round(origin_longitude, 9),
        "origin_altitude": round(origin_altitude, 3),
        "model_scale": round(scale, 9),
        "model_heading_deg": round(heading, 4),
        "matched_count": original_match_count,
        "inlier_count": len(inliers),
        "rtk_count": rtk_count,
        "horizontal_rmse_m": round(horizontal_rmse, 3),
        "vertical_rmse_m": round(vertical_rmse, 3),
        "confidence": confidence,
        "warnings": warnings,
        "matched_images": [matches[index]["name"] for index in inliers[:20]],
        "method": "Camera-RTK constrained 3D similarity",
    }


def auto_georeference_project(
    project: dict[str, Any],
    model_center: list[float],
    viewer_transform: str = "",
) -> dict[str, Any]:
    center = [_float(value) for value in (model_center + [0, 0, 0])[:3]]
    matches, counts = collect_project_matches(project, center, viewer_transform)
    try:
        result = fit_georeference(matches)
    except ValueError as exc:
        detail = (
            f"{exc}。当前读取到 {counts['posed_cameras']} 个有效 Camera 位姿，"
            f"其中 {counts['linked_images']} 个已按文件名关联项目图片，"
            f"{counts['geotagged_images']} 张包含经纬度和高程。"
        )
        raise ValueError(detail) from exc
    result["source_counts"] = counts
    result["model_center"] = center
    result["viewer_transform"] = viewer_transform
    return result
