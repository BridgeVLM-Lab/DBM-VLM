from __future__ import annotations

import csv
import hashlib
import io
import json
import math
import re
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from xml.etree import ElementTree
from xml.sax.saxutils import escape


EARTH_LAT_M = 110_540.0
WPML_NAMESPACE = "http://www.dji.com/wpmz/1.0.6"
M4E_DRONE_ENUM = 99
M4E_PAYLOAD_ENUM = 88


DEFAULT_PLANNING: dict[str, Any] = {
    "drone_model": "DJI Matrice 4E",
    "stand_off_distance": 2.0,
    "forward_overlap": 20.0,
    "side_overlap": 20.0,
    "takeoff_security_height": 20.0,
    "entry_mode": "safe",
    "entry_clearance_m": 2.0,
    "transition_speed_mps": 1.0,
    "rth_height": 30.0,
    "finish_action": "goHome",
    "height_mode": "relativeToStartPoint",
    "takeoff_reference_altitude": 0.0,
    "flight_reference_confirmed": False,
    "georeference_rtk_count": 0,
    "model_scale": 1.0,
    "model_heading_deg": 0.0,
    "model_center": [0.0, 0.0, 0.0],
    "camera_profile": "M4E_WIDE_24MM",
    "bridge_length_m": 40.0,
    "bridge_width_m": 12.0,
    "bridge_height_m": 4.0,
    "route_axis": "auto",
    "axis_vector": [1.0, 0.0, 0.0],
    "axis_start": None,
    "axis_end": None,
    "route_center": [0.0, 0.0, 0.0],
    "surface_origin": [0.0, -2.0, 0.0],
    "surface_normal": [0.0, -1.0, 0.0],
    "oriented_size": [40.0, 12.0, 4.0],
    "spacing_mode": "overlap",
    "photo_spacing_m": 1.0,
    "lane_spacing_m": 1.0,
    "orientation_source": "fallback",
    "route_pattern": "longitudinal",
    "inspection_surface": "underside",
    "execution_mode": "dji-wpml",
    "localization_source": "onboard-dead-reckoning",
    "local_reference_confirmed": False,
    "local_max_speed_mps": 1.0,
    "local_max_acceleration_mps2": 0.5,
    "localization_max_age_ms": 300,
    "localization_max_horizontal_sigma_m": 0.25,
    "localization_max_vertical_sigma_m": 0.35,
    "localization_loss_timeout_s": 0.8,
    "minimum_clearance_m": 1.0,
    "obstacle_braking_enabled": True,
    "manual_override_enabled": True,
    "localization_loss_action": "brake-hover",
}


def _number(value: Any, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _value(item: dict[str, Any], *names: str) -> Any:
    normalized = {str(key).strip().lower().replace(" ", "_"): value for key, value in item.items()}
    for name in names:
        if name in normalized and normalized[name] not in (None, ""):
            return normalized[name]
    return None


def _vector(value: Any, fallback: list[float], *, nullable: bool = False) -> list[float] | None:
    if nullable and value in (None, ""):
        return None
    items = list(value) if isinstance(value, (list, tuple)) else fallback
    return [_number(item, fallback[index]) for index, item in enumerate((items + fallback)[:3])]


def _planning(route: dict[str, Any]) -> dict[str, Any]:
    supplied = route.get("planning") or {}
    legacy_density = (
        "orientation_source" not in supplied
        and _number(supplied.get("forward_overlap"), 20) == 75
        and _number(supplied.get("side_overlap"), 20) == 65
    )
    values = {**DEFAULT_PLANNING, **supplied}
    if legacy_density:
        values["forward_overlap"] = 20.0
        values["side_overlap"] = 20.0
    values["drone_model"] = "DJI Matrice 4E"
    values["stand_off_distance"] = max(0.1, _number(values.get("stand_off_distance"), 2))
    values["forward_overlap"] = min(95.0, max(0.0, _number(values.get("forward_overlap"), 20)))
    values["side_overlap"] = min(95.0, max(0.0, _number(values.get("side_overlap"), 20)))
    values["takeoff_security_height"] = min(1500.0, max(1.2, _number(values.get("takeoff_security_height"), 20)))
    if values.get("entry_mode") not in {"safe", "manual-hover"}:
        values["entry_mode"] = "safe"
    values["entry_clearance_m"] = min(50.0, max(0.5, _number(values.get("entry_clearance_m"), 2)))
    values["transition_speed_mps"] = min(15.0, max(0.2, _number(values.get("transition_speed_mps"), 1)))
    values["rth_height"] = min(1500.0, max(2.0, _number(values.get("rth_height"), 30)))
    values["model_scale"] = max(0.000001, _number(values.get("model_scale"), 1))
    values["model_heading_deg"] = _number(values.get("model_heading_deg")) % 360
    values["bridge_length_m"] = max(0.5, _number(values.get("bridge_length_m"), 40))
    values["bridge_width_m"] = max(0.5, _number(values.get("bridge_width_m"), 12))
    values["bridge_height_m"] = max(0.5, _number(values.get("bridge_height_m"), 4))
    values["camera_profile"] = "M4E_WIDE_24MM"
    if values.get("route_axis") not in {"auto", "custom", "x", "z"}:
        values["route_axis"] = "auto"
    if values.get("route_pattern") not in {"longitudinal", "transverse", "pier-orbit"}:
        values["route_pattern"] = "longitudinal"
    if values.get("inspection_surface") not in {"top", "underside", "side-left", "side-right"}:
        values["inspection_surface"] = "underside"
    if values.get("execution_mode") not in {"dji-wpml", "local-autonomy"}:
        values["execution_mode"] = "dji-wpml"
    if values.get("localization_source") not in {
        "onboard-dead-reckoning", "hybrid-localization", "uwb", "visual-fiducial", "onboard-vps"
    }:
        values["localization_source"] = "onboard-dead-reckoning"
    values["local_reference_confirmed"] = bool(values.get("local_reference_confirmed", False))
    values["local_max_speed_mps"] = min(2.0, max(0.2, _number(values.get("local_max_speed_mps"), 1)))
    values["local_max_acceleration_mps2"] = min(2.0, max(0.1, _number(values.get("local_max_acceleration_mps2"), 0.5)))
    values["localization_max_age_ms"] = min(2000, max(50, int(_number(values.get("localization_max_age_ms"), 300))))
    values["localization_max_horizontal_sigma_m"] = min(2.0, max(0.05, _number(values.get("localization_max_horizontal_sigma_m"), 0.25)))
    values["localization_max_vertical_sigma_m"] = min(2.0, max(0.05, _number(values.get("localization_max_vertical_sigma_m"), 0.35)))
    values["localization_loss_timeout_s"] = min(5.0, max(0.1, _number(values.get("localization_loss_timeout_s"), 0.8)))
    values["minimum_clearance_m"] = min(20.0, max(0.5, _number(values.get("minimum_clearance_m"), 1)))
    values["obstacle_braking_enabled"] = bool(values.get("obstacle_braking_enabled", True))
    values["manual_override_enabled"] = True
    values["localization_loss_action"] = "brake-hover"
    center = list(values.get("model_center") or [0, 0, 0])
    values["model_center"] = [_number(value) for value in (center + [0, 0, 0])[:3]]
    values["axis_vector"] = _vector(values.get("axis_vector"), [1, 0, 0])
    values["axis_start"] = _vector(values.get("axis_start"), [0, 0, 0], nullable=True)
    values["axis_end"] = _vector(values.get("axis_end"), [0, 0, 0], nullable=True)
    values["route_center"] = _vector(values.get("route_center"), [0, 0, 0])
    values["surface_origin"] = _vector(values.get("surface_origin"), [0, -2, 0])
    values["surface_normal"] = _vector(values.get("surface_normal"), [0, -1, 0])
    values["oriented_size"] = _vector(values.get("oriented_size"), [40, 12, 4])
    values["spacing_mode"] = values.get("spacing_mode") if values.get("spacing_mode") in {"overlap", "manual"} else "overlap"
    values["photo_spacing_m"] = max(0.05, _number(values.get("photo_spacing_m"), 1))
    values["lane_spacing_m"] = max(0.05, _number(values.get("lane_spacing_m"), 1))
    if values.get("orientation_source") not in {"pca", "manual", "fallback"}:
        values["orientation_source"] = "fallback"
    if values.get("finish_action") not in {"goHome", "autoLand", "noAction", "gotoFirstWaypoint"}:
        values["finish_action"] = "goHome"
    values["height_mode"] = "relativeToStartPoint"
    values["takeoff_reference_altitude"] = _number(values.get("takeoff_reference_altitude"))
    values["flight_reference_confirmed"] = bool(values.get("flight_reference_confirmed", False))
    values["georeference_rtk_count"] = max(0, int(_number(values.get("georeference_rtk_count"))))
    return values


def _waypoint(index: int, **values: Any) -> dict[str, Any]:
    return {
        "id": str(values.get("id") or f"wp-{index + 1}"),
        "name": str(values.get("name") or f"航点 {index + 1:02d}"),
        "x": round(_number(values.get("x")), 6),
        "y": round(_number(values.get("y")), 6),
        "z": round(_number(values.get("z")), 6),
        "latitude": values.get("latitude"),
        "longitude": values.get("longitude"),
        "altitude": round(_number(values.get("altitude")), 3),
        "heading": round(_number(values.get("heading")), 2),
        "gimbal_pitch": round(_number(values.get("gimbal_pitch"), -45), 2),
        "stay_seconds": round(max(0, _number(values.get("stay_seconds"))), 2),
        "action": str(values.get("action") or "拍照"),
    }


def _gps_to_local(points: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, float]]:
    first = points[0]
    origin_lat = _number(first.get("latitude"))
    origin_lon = _number(first.get("longitude"))
    origin_alt = _number(first.get("altitude"))
    lon_scale = 111_320.0 * max(0.05, math.cos(math.radians(origin_lat)))
    result = []
    for index, point in enumerate(points):
        latitude = _number(point.get("latitude"), origin_lat)
        longitude = _number(point.get("longitude"), origin_lon)
        altitude = _number(point.get("altitude"), origin_alt)
        values = {
            **point,
            "latitude": latitude,
            "longitude": longitude,
            "altitude": altitude,
            "x": (longitude - origin_lon) * lon_scale,
            "y": altitude - origin_alt,
            "z": (latitude - origin_lat) * EARTH_LAT_M,
        }
        result.append(_waypoint(index, **values))
    return result, {
        "origin_latitude": origin_lat,
        "origin_longitude": origin_lon,
        "origin_altitude": origin_alt,
    }


def _parse_csv(content: bytes) -> tuple[list[dict[str, Any]], bool]:
    text = content.decode("utf-8-sig", errors="replace")
    reader = csv.DictReader(io.StringIO(text))
    points: list[dict[str, Any]] = []
    gps = False
    for index, row in enumerate(reader):
        latitude = _value(row, "latitude", "lat", "纬度")
        longitude = _value(row, "longitude", "lon", "lng", "经度")
        gps = gps or (latitude is not None and longitude is not None)
        points.append(_waypoint(
            index,
            id=_value(row, "id", "waypoint_id"),
            name=_value(row, "name", "waypoint", "航点"),
            x=_value(row, "x", "east", "easting"),
            y=_value(row, "y", "up", "height"),
            z=_value(row, "z", "north", "northing"),
            latitude=_number(latitude) if latitude is not None else None,
            longitude=_number(longitude) if longitude is not None else None,
            altitude=_value(row, "altitude", "alt", "height", "高度"),
            heading=_value(row, "heading", "yaw", "航向"),
            gimbal_pitch=_value(row, "gimbal_pitch", "gimbal", "pitch", "云台俯仰"),
            stay_seconds=_value(row, "stay_seconds", "stay", "停留时间"),
            action=_value(row, "action", "动作"),
        ))
    return points, gps


def _parse_json(content: bytes) -> tuple[list[dict[str, Any]], bool, dict[str, Any]]:
    raw = json.loads(content.decode("utf-8-sig"))
    metadata: dict[str, Any] = {}
    if isinstance(raw, dict) and raw.get("type") == "FeatureCollection":
        feature = next((item for item in raw.get("features", []) if item.get("geometry", {}).get("type") == "LineString"), {})
        raw = feature
    if isinstance(raw, dict) and raw.get("type") == "Feature":
        coordinates = raw.get("geometry", {}).get("coordinates", [])
        points = [
            _waypoint(index, longitude=item[0], latitude=item[1], altitude=item[2] if len(item) > 2 else 0)
            for index, item in enumerate(coordinates)
        ]
        return points, True, raw.get("properties") or {}
    if isinstance(raw, dict):
        metadata = raw
        items = raw.get("waypoints") or raw.get("route") or raw.get("points") or []
    elif isinstance(raw, list):
        items = raw
    else:
        items = []
    points = []
    gps = False
    for index, item in enumerate(items):
        if not isinstance(item, dict):
            continue
        latitude = _value(item, "latitude", "lat")
        longitude = _value(item, "longitude", "lon", "lng")
        gps = gps or (latitude is not None and longitude is not None)
        values = {
            **item,
            "latitude": _number(latitude) if latitude is not None else None,
            "longitude": _number(longitude) if longitude is not None else None,
        }
        points.append(_waypoint(index, **values))
    return points, gps, metadata


def _xml_coordinates(content: bytes) -> list[dict[str, Any]]:
    root = ElementTree.fromstring(content)
    points: list[dict[str, Any]] = []
    for placemark in root.iter():
        if placemark.tag.rsplit("}", 1)[-1].lower() != "placemark":
            continue
        coordinate_text = ""
        altitude = 0.0
        for child in placemark.iter():
            tag = child.tag.rsplit("}", 1)[-1].lower()
            if tag == "coordinates" and child.text:
                coordinate_text = child.text.strip()
            elif tag in {"executeheight", "ellipsoidheight", "height"} and child.text:
                altitude = _number(child.text, altitude)
        for token in coordinate_text.split():
            values = token.split(",")
            if len(values) >= 2:
                points.append({
                    "longitude": _number(values[0]),
                    "latitude": _number(values[1]),
                    "altitude": _number(values[2], altitude) if len(values) > 2 else altitude,
                })
    if points:
        return points
    for element in root.iter():
        tag = element.tag.rsplit("}", 1)[-1].lower()
        if tag == "coordinates" and element.text:
            for token in re.split(r"\s+", element.text.strip()):
                values = token.split(",")
                if len(values) >= 2:
                    points.append({
                        "longitude": _number(values[0]),
                        "latitude": _number(values[1]),
                        "altitude": _number(values[2]) if len(values) > 2 else 0,
                    })
    if points:
        return points
    for element in root.iter():
        tag = element.tag.rsplit("}", 1)[-1].lower()
        if tag not in {"trkpt", "rtept", "wpt"}:
            continue
        altitude = 0.0
        for child in element:
            if child.tag.rsplit("}", 1)[-1].lower() == "ele":
                altitude = _number(child.text)
        points.append({
            "latitude": _number(element.get("lat")),
            "longitude": _number(element.get("lon")),
            "altitude": altitude,
        })
    return points


def _parse_kmz(content: bytes) -> list[dict[str, Any]]:
    with zipfile.ZipFile(io.BytesIO(content)) as archive:
        names = [name for name in archive.namelist() if name.lower().endswith((".kml", ".wpml"))]
        if not names:
            return []
        preferred = next((name for name in names if name.lower().endswith("waylines.wpml")), names[0])
        return _xml_coordinates(archive.read(preferred))


def _parse_srt(content: bytes) -> list[dict[str, Any]]:
    text = content.decode("utf-8-sig", errors="replace")
    pattern = re.compile(
        r"(?:latitude|lat)\s*[:=]\s*(-?\d+(?:\.\d+)?).*?"
        r"(?:longitude|lon|lng)\s*[:=]\s*(-?\d+(?:\.\d+)?).*?"
        r"(?:(?:rel_)?alt(?:itude)?)\s*[:=]\s*(-?\d+(?:\.\d+)?)",
        re.IGNORECASE,
    )
    return [
        {"latitude": _number(match[0]), "longitude": _number(match[1]), "altitude": _number(match[2])}
        for match in pattern.findall(text)
    ]


def _parse_wpl(content: bytes) -> list[dict[str, Any]]:
    lines = content.decode("utf-8-sig", errors="replace").splitlines()
    points = []
    for line in lines:
        parts = re.split(r"\s+", line.strip())
        if len(parts) < 12 or not parts[0].isdigit():
            continue
        points.append({
            "latitude": _number(parts[8]),
            "longitude": _number(parts[9]),
            "altitude": _number(parts[10]),
        })
    return points


def parse_route_file(filename: str, content: bytes) -> dict[str, Any]:
    suffix = Path(filename).suffix.lower()
    metadata: dict[str, Any] = {}
    gps = False
    if suffix == ".csv":
        points, gps = _parse_csv(content)
    elif suffix in {".json", ".geojson"}:
        points, gps, metadata = _parse_json(content)
    elif suffix in {".kml", ".gpx", ".xml", ".wpml"}:
        points = [_waypoint(index, **item) for index, item in enumerate(_xml_coordinates(content))]
        gps = True
    elif suffix == ".kmz":
        points = [_waypoint(index, **item) for index, item in enumerate(_parse_kmz(content))]
        gps = True
    elif suffix == ".srt":
        points = [_waypoint(index, **item) for index, item in enumerate(_parse_srt(content))]
        gps = True
    elif suffix in {".waypoints", ".wpl"}:
        points = [_waypoint(index, **item) for index, item in enumerate(_parse_wpl(content))]
        gps = True
    else:
        raise ValueError(f"暂不支持 {suffix or '未知'} 航线文件")
    if len(points) < 2:
        raise ValueError("航线文件中至少需要两个有效航点")
    if gps:
        points, origin = _gps_to_local(points)
    else:
        origin = {
            "origin_latitude": _number(metadata.get("origin_latitude")),
            "origin_longitude": _number(metadata.get("origin_longitude")),
            "origin_altitude": _number(metadata.get("origin_altitude")),
        }
    return {
        "name": str(metadata.get("name") or Path(filename).stem),
        "description": str(metadata.get("description") or f"由 {filename} 导入"),
        "coordinate_mode": "gps" if gps else "local",
        "source_type": "import",
        "speed_mps": max(0.2, _number(metadata.get("speed_mps"), 3)),
        "closed_loop": bool(metadata.get("closed_loop", False)),
        "is_active": True,
        **origin,
        "planning": {**DEFAULT_PLANNING, **(metadata.get("planning") or {})},
        "waypoints": points,
    }


def _geo(route: dict[str, Any], waypoint: dict[str, Any]) -> tuple[float, float, float]:
    latitude = waypoint.get("latitude")
    longitude = waypoint.get("longitude")
    if latitude is not None and longitude is not None:
        return _number(latitude), _number(longitude), _number(waypoint.get("altitude"))
    origin_lat = _number(route.get("origin_latitude"))
    origin_lon = _number(route.get("origin_longitude"))
    origin_alt = _number(route.get("origin_altitude"))
    if not (-90 <= origin_lat <= 90 and -180 <= origin_lon <= 180) or (
        abs(origin_lat) < 1e-12 and abs(origin_lon) < 1e-12
    ):
        raise ValueError("导出地理航线前，请先填写航线的基准纬度和基准经度")
    planning = _planning(route)
    scale = planning["model_scale"]
    yaw = math.radians(planning["model_heading_deg"])
    x = _number(waypoint.get("x")) * scale
    z = _number(waypoint.get("z")) * scale
    # Three.js is right-handed with Y up: when model +X points east, model -Z
    # points north. Keep that handedness conversion explicit for executable
    # geographic routes.
    east = x * math.cos(yaw) + z * math.sin(yaw)
    north = x * math.sin(yaw) - z * math.cos(yaw)
    lon_scale = 111_320.0 * max(0.05, math.cos(math.radians(origin_lat)))
    return (
        origin_lat + north / EARTH_LAT_M,
        origin_lon + east / lon_scale,
        origin_alt + _number(waypoint.get("y")) * scale,
    )


def _kml_document(route: dict[str, Any]) -> bytes:
    coordinates = " ".join(
        f"{lon:.8f},{lat:.8f},{alt:.3f}" for lat, lon, alt in (_geo(route, item) for item in route["waypoints"])
    )
    name = escape(str(route.get("name") or "BridgeGuard route"))
    text = f'''<?xml version="1.0" encoding="UTF-8"?>
<kml xmlns="http://www.opengis.net/kml/2.2"><Document><name>{name}</name>
<Placemark><name>{name}</name><LineString><altitudeMode>absolute</altitudeMode><coordinates>{coordinates}</coordinates></LineString></Placemark>
</Document></kml>'''
    return text.encode("utf-8")


def _gpx_document(route: dict[str, Any]) -> bytes:
    points = []
    for index, item in enumerate(route["waypoints"]):
        lat, lon, alt = _geo(route, item)
        points.append(f'<rtept lat="{lat:.8f}" lon="{lon:.8f}"><ele>{alt:.3f}</ele><name>WP{index + 1:02d}</name></rtept>')
    return (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<gpx version="1.1" creator="BridgeGuard" xmlns="http://www.topografix.com/GPX/1/1">'
        f'<rte><name>{escape(str(route.get("name") or "BridgeGuard route"))}</name>{"".join(points)}</rte></gpx>'
    ).encode("utf-8")


def _route_distance(route: dict[str, Any]) -> float:
    points = route.get("waypoints") or []
    planning = _planning(route)
    scale = planning["model_scale"]
    return sum(
        math.dist(
            (_number(previous.get("x")), _number(previous.get("y")), _number(previous.get("z"))),
            (_number(current.get("x")), _number(current.get("y")), _number(current.get("z"))),
        ) * scale
        for previous, current in zip(points, points[1:])
    )


def _normalize3(vector: tuple[float, float, float], fallback: tuple[float, float, float]) -> tuple[float, float, float]:
    length = math.sqrt(sum(value * value for value in vector))
    if length < 1e-9:
        return fallback
    return tuple(value / length for value in vector)


def _bridge_local_basis(planning: dict[str, Any]) -> dict[str, list[float]]:
    """Build a level bridge frame: S forward, T cross-track, U upward."""
    raw_axis = planning.get("axis_vector") or [1, 0, 0]
    forward = _normalize3((_number(raw_axis[0]), 0.0, _number(raw_axis[2])), (1.0, 0.0, 0.0))
    # forward x up gives the cross-track direction used by the Three.js planner.
    cross_track = _normalize3((-forward[2], 0.0, forward[0]), (0.0, 0.0, 1.0))
    return {
        "s_forward": [round(value, 9) for value in forward],
        "t_cross_track": [round(value, 9) for value in cross_track],
        "u_up": [0.0, 1.0, 0.0],
    }


def _bridge_local_point(
    waypoint: dict[str, Any], origin: dict[str, Any], planning: dict[str, Any], basis: dict[str, list[float]]
) -> list[float]:
    scale = planning["model_scale"]
    delta = (
        _number(waypoint.get("x")) - _number(origin.get("x")),
        _number(waypoint.get("y")) - _number(origin.get("y")),
        _number(waypoint.get("z")) - _number(origin.get("z")),
    )
    forward = basis["s_forward"]
    cross_track = basis["t_cross_track"]
    return [
        round(sum(delta[index] * forward[index] for index in range(3)) * scale, 4),
        round(sum(delta[index] * cross_track[index] for index in range(3)) * scale, 4),
        round(delta[1] * scale, 4),
    ]


def _local_mission_payload(route: dict[str, Any]) -> dict[str, Any]:
    points = route.get("waypoints") or []
    if len(points) < 2:
        raise ValueError("至少标记一个安全入口点和一个巡检航点后才能导出无GNSS任务包")
    planning = _planning(route)
    legacy_route = "planning" not in route
    if legacy_route:
        planning.update({
            "execution_mode": "local-autonomy",
            "entry_mode": "manual-hover",
            "finish_action": "noAction",
            "localization_source": "onboard-dead-reckoning",
            "local_reference_confirmed": False,
        })
    onboard_dead_reckoning = planning["localization_source"] == "onboard-dead-reckoning"
    if planning["execution_mode"] != "local-autonomy":
        raise ValueError("请先把任务执行模式切换为 BridgeGuard 本地闭环 / 无GNSS")
    entry_points = [item for item in points if item.get("role") == "entry"]
    if legacy_route and not entry_points:
        inspection_seed = [item for item in points if item.get("role") != "entry"]
        if inspection_seed:
            generated_entry = dict(inspection_seed[0])
            generated_entry.update({
                "id": f"entry-{generated_entry.get('id') or 'legacy'}",
                "name": "安全入口点（导出时补建）",
                "role": "entry",
                "action": "仅飞行",
                "stay_seconds": 0,
            })
            points = [generated_entry, *inspection_seed]
            entry_points = [generated_entry]
    if len(entry_points) != 1 or points[0].get("role") != "entry":
        raise ValueError("无GNSS任务必须把唯一的安全入口点放在航线首位")
    inspection_points = [item for item in points if item.get("role") != "entry"]
    if not inspection_points:
        raise ValueError("无GNSS任务至少需要一个巡检航点")
    if any(str(item.get("action") or "拍照") != "拍照" for item in inspection_points):
        raise ValueError("无GNSS任务要求每个巡检航点都执行拍照")
    if not planning["obstacle_braking_enabled"] or not planning["manual_override_enabled"]:
        raise ValueError("无GNSS任务必须启用障碍刹停和遥控器人工接管")

    entry = points[0]
    basis = _bridge_local_basis(planning)
    bridge_axis_heading = math.degrees(math.atan2(basis["s_forward"][0], basis["s_forward"][2]))
    speed = min(planning["local_max_speed_mps"], max(0.2, _number(route.get("speed_mps"), 1)))
    local_points: list[dict[str, Any]] = []
    for index, item in enumerate(points):
        coordinates = _bridge_local_point(item, entry, planning, basis)
        target = item.get("camera_target")
        target_local = _bridge_local_point(
            {"x": target[0], "y": target[1], "z": target[2]}, entry, planning, basis
        ) if isinstance(target, (list, tuple)) and len(target) >= 3 else None
        heading = ((_number(item.get("heading")) - bridge_axis_heading + 180) % 360) - 180
        role = "entry" if item.get("role") == "entry" else "inspection"
        local_points.append({
            "sequence": index,
            "id": str(item.get("id") or f"wp-{index + 1}"),
            "name": str(item.get("name") or f"航点 {index + 1:03d}"),
            "role": role,
            "position_stu_m": coordinates,
            "body_yaw_relative_bridge_deg": round(heading, 2),
            "gimbal_pitch_deg": round(min(30.0, max(-90.0, _number(item.get("gimbal_pitch"), -45))), 2),
            "camera_target_stu_m": target_local,
            "speed_mps": speed if role == "inspection" else min(speed, planning["transition_speed_mps"]),
            "dwell_s": round(max(0.0, _number(item.get("stay_seconds"))), 2),
            "action": "none" if role == "entry" else "take_photo",
        })

    return {
        "schema": "com.bridgescan.local-mission",
        "schema_version": "1.0.0",
        "mission": {
            "name": str(route.get("name") or "BridgeGuard local mission"),
            "description": str(route.get("description") or ""),
            "target_aircraft": "DJI Matrice 4E",
            "execution_mode": "onboard-dead-reckoning" if onboard_dead_reckoning else "local-closed-loop",
            "gnss_required": False,
            "native_pilot2_import": False,
            "required_executor": "BridgeGuard Flight Executor for DJI MSDK 5",
            "entry_procedure": "manual-hover-register-origin",
            "finish_action": "brake-hover-for-manual-takeover",
            "controller_frequency_hz": 20,
            "flight_control_api": "DJI MSDK 5 advanced virtual stick",
            "created_at": datetime.now(timezone.utc).isoformat(),
        },
        "coordinate_frame": {
            "name": "BRIDGE_STU_Y_UP",
            "origin": "first-entry-waypoint",
            "units": "metre",
            "axes": {"S": "bridge-forward", "T": "cross-track", "U": "up"},
            "model_basis": basis,
            "model_scale": planning["model_scale"],
            "field_registration": [
                "Manually hover at the green entry point",
                "Align aircraft nose with bridge +S direction",
                "Register local origin and heading in BridgeGuard Flight Executor",
            ],
        },
        "localization": {
            "source": planning["localization_source"],
            "external_realtime_pose_required": planning["localization_source"] not in {"onboard-vps", "onboard-dead-reckoning"},
            "onboard_velocity_integration": onboard_dead_reckoning,
            "onboard_heading_feedback": onboard_dead_reckoning,
            "onboard_altitude_feedback": onboard_dead_reckoning,
            "transport": {
                "protocol": "UDP",
                "default_listen_port": 14560,
                "encoding": "UTF-8 JSON object per datagram",
                "required_fields": ["timestamp_ms", "s_m", "t_m", "u_m", "yaw_deg"],
                "quality_fields": ["horizontal_sigma_m", "vertical_sigma_m", "confidence"],
            },
            "maximum_pose_age_ms": planning["localization_max_age_ms"],
            "maximum_horizontal_sigma_m": planning["localization_max_horizontal_sigma_m"],
            "maximum_vertical_sigma_m": planning["localization_max_vertical_sigma_m"],
            "loss_timeout_s": planning["localization_loss_timeout_s"],
            "loss_action": "brake-hover",
        },
        "safety": {
            "maximum_speed_mps": planning["local_max_speed_mps"],
            "maximum_acceleration_mps2": planning["local_max_acceleration_mps2"],
            "minimum_clearance_m": planning["minimum_clearance_m"],
            "obstacle_braking_required": True,
            "manual_override_required": True,
            "automatic_rth_below_bridge": False,
            "rc_stick_takeover_threshold": 100,
            "waypoint_position_tolerance_m": 0.20,
            "waypoint_vertical_tolerance_m": 0.15,
            "waypoint_yaw_tolerance_deg": 8.0,
            "waypoint_settle_time_s": 0.60,
            "reference_reviewed": planning["local_reference_confirmed"],
        },
        "waypoints": local_points,
    }


def _local_mission_archive(route: dict[str, Any]) -> bytes:
    payload = _local_mission_payload(route)
    mission_json = json.dumps(payload, ensure_ascii=False, indent=2).encode("utf-8")
    csv_stream = io.StringIO()
    fields = [
        "sequence", "id", "name", "role", "s_m", "t_m", "u_m", "yaw_deg",
        "gimbal_pitch_deg", "speed_mps", "dwell_s", "action",
    ]
    writer = csv.DictWriter(csv_stream, fieldnames=fields)
    writer.writeheader()
    for item in payload["waypoints"]:
        position = item["position_stu_m"]
        writer.writerow({
            "sequence": item["sequence"], "id": item["id"], "name": item["name"], "role": item["role"],
            "s_m": position[0], "t_m": position[1], "u_m": position[2],
            "yaw_deg": item["body_yaw_relative_bridge_deg"], "gimbal_pitch_deg": item["gimbal_pitch_deg"],
            "speed_mps": item["speed_mps"], "dwell_s": item["dwell_s"], "action": item["action"],
        })
    waypoints_csv = csv_stream.getvalue().encode("utf-8-sig")
    checklist = (
        "BridgeGuard Matrice 4E 无GNSS梁底任务 - 现场检查\r\n"
        "1. 本ZIP不是DJI Pilot 2原生KMZ，必须由BridgeGuard Flight Executor导入。\r\n"
        "2. 先人工飞至绿色入口点，机头对准桥轴+S方向，再标定局部原点与航向。\r\n"
        "3. 机载航位推算模式无需UWB；执行端读取M4E速度、航向和高度，按入口点开始累计每段距离。\r\n"
        "4. M4E避障设为刹停，失定位动作设为刹停悬停，禁止梁底自动返航爬升。\r\n"
        "5. 低速空载试飞入口段，逐段验证净空；飞手全程握持遥控器并可立即接管。\r\n"
        "6. 开始前确认执行端显示机载速度、航向和高度数据可用；完成后悬停并由飞手接管。\r\n"
        "7. 单跨短距离仍会有累计误差；必须在开阔场地先验证前后、横移、转向、拍照和人工接管。\r\n"
        "8. 本包只能由已配置DJI MSDK密钥的BridgeGuard执行端运行，不能直接导入Pilot 2。\r\n"
    ).encode("utf-8-sig")
    files = {"mission.json": mission_json, "waypoints.csv": waypoints_csv, "FIELD_CHECKLIST.txt": checklist}
    checksums = "\n".join(f"{hashlib.sha256(content).hexdigest()}  {name}" for name, content in files.items()).encode("ascii")
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        for name, content in files.items():
            archive.writestr(name, content)
        archive.writestr("SHA256SUMS.txt", checksums)
    return buffer.getvalue()


def _wpml_mission_config(route: dict[str, Any]) -> str:
    planning = _planning(route)
    entry_mode = "pointToPoint" if planning["entry_mode"] == "manual-hover" else "safely"
    rc_lost_action = "hover" if planning.get("inspection_surface") == "underside" else "goBack"
    return f'''<wpml:missionConfig>
<wpml:flyToWaylineMode>{entry_mode}</wpml:flyToWaylineMode>
<wpml:finishAction>{planning["finish_action"]}</wpml:finishAction>
<wpml:exitOnRCLost>executeLostAction</wpml:exitOnRCLost>
<wpml:executeRCLostAction>{rc_lost_action}</wpml:executeRCLostAction>
<wpml:takeOffSecurityHeight>{planning["takeoff_security_height"]:.2f}</wpml:takeOffSecurityHeight>
<wpml:globalTransitionalSpeed>{planning["transition_speed_mps"]:.2f}</wpml:globalTransitionalSpeed>
<wpml:globalRTHHeight>{planning["rth_height"]:.2f}</wpml:globalRTHHeight>
<wpml:droneInfo><wpml:droneEnumValue>{M4E_DRONE_ENUM}</wpml:droneEnumValue><wpml:droneSubEnumValue>0</wpml:droneSubEnumValue></wpml:droneInfo>
<wpml:payloadInfo><wpml:payloadEnumValue>{M4E_PAYLOAD_ENUM}</wpml:payloadEnumValue><wpml:payloadSubEnumValue>0</wpml:payloadSubEnumValue><wpml:payloadPositionIndex>0</wpml:payloadPositionIndex></wpml:payloadInfo>
</wpml:missionConfig>'''


def _wpml_heading(item: dict[str, Any], planning: dict[str, Any]) -> str:
    heading = ((180 - _number(item.get("heading")) - planning["model_heading_deg"] + 180) % 360) - 180
    return f'''<wpml:waypointHeadingParam>
<wpml:waypointHeadingMode>smoothTransition</wpml:waypointHeadingMode>
<wpml:waypointHeadingAngle>{heading:.2f}</wpml:waypointHeadingAngle>
<wpml:waypointPoiPoint>0.000000,0.000000,0.000000</wpml:waypointPoiPoint>
<wpml:waypointHeadingPathMode>followBadArc</wpml:waypointHeadingPathMode>
</wpml:waypointHeadingParam>'''


def _wpml_turn() -> str:
    return '''<wpml:waypointTurnParam>
<wpml:waypointTurnMode>toPointAndStopWithDiscontinuityCurvature</wpml:waypointTurnMode>
<wpml:waypointTurnDampingDist>0.20</wpml:waypointTurnDampingDist>
</wpml:waypointTurnParam>'''


def _wpml_actions(index: int, item: dict[str, Any], stop_recording: bool = False) -> str:
    pitch = min(30.0, max(-90.0, _number(item.get("gimbal_pitch"), -45)))
    actions: list[str] = []
    if item.get("role") != "entry":
        actions.append(f'''<wpml:action><wpml:actionId>{index * 10}</wpml:actionId>
<wpml:actionActuatorFunc>gimbalRotate</wpml:actionActuatorFunc>
<wpml:actionActuatorFuncParam><wpml:gimbalRotateMode>absoluteAngle</wpml:gimbalRotateMode>
<wpml:gimbalPitchRotateEnable>1</wpml:gimbalPitchRotateEnable><wpml:gimbalPitchRotateAngle>{pitch:.2f}</wpml:gimbalPitchRotateAngle>
<wpml:gimbalRollRotateEnable>0</wpml:gimbalRollRotateEnable><wpml:gimbalRollRotateAngle>0</wpml:gimbalRollRotateAngle>
<wpml:gimbalYawRotateEnable>0</wpml:gimbalYawRotateEnable><wpml:gimbalYawRotateAngle>0</wpml:gimbalYawRotateAngle>
<wpml:gimbalRotateTimeEnable>0</wpml:gimbalRotateTimeEnable><wpml:gimbalRotateTime>0</wpml:gimbalRotateTime>
<wpml:payloadPositionIndex>0</wpml:payloadPositionIndex></wpml:actionActuatorFuncParam></wpml:action>''')
    action = str(item.get("action") or "拍照")
    if item.get("role") == "entry":
        action = "仅飞行"
    if action == "拍照":
        actions.append(f'''<wpml:action><wpml:actionId>{index * 10 + 1}</wpml:actionId><wpml:actionActuatorFunc>takePhoto</wpml:actionActuatorFunc>
<wpml:actionActuatorFuncParam><wpml:fileSuffix>WP_{index + 1:03d}</wpml:fileSuffix><wpml:payloadPositionIndex>0</wpml:payloadPositionIndex></wpml:actionActuatorFuncParam></wpml:action>''')
    elif action == "录像":
        actions.append(f'''<wpml:action><wpml:actionId>{index * 10 + 1}</wpml:actionId><wpml:actionActuatorFunc>startRecord</wpml:actionActuatorFunc>
<wpml:actionActuatorFuncParam><wpml:fileSuffix>WP_{index + 1:03d}</wpml:fileSuffix><wpml:payloadPositionIndex>0</wpml:payloadPositionIndex></wpml:actionActuatorFuncParam></wpml:action>''')
    if stop_recording:
        actions.append(f'''<wpml:action><wpml:actionId>{index * 10 + 2}</wpml:actionId><wpml:actionActuatorFunc>stopRecord</wpml:actionActuatorFunc>
<wpml:actionActuatorFuncParam><wpml:payloadPositionIndex>0</wpml:payloadPositionIndex></wpml:actionActuatorFuncParam></wpml:action>''')
    stay = max(0.0, _number(item.get("stay_seconds")))
    if stay:
        actions.append(f'''<wpml:action><wpml:actionId>{index * 10 + 3}</wpml:actionId><wpml:actionActuatorFunc>hover</wpml:actionActuatorFunc>
<wpml:actionActuatorFuncParam><wpml:hoverTime>{stay:.2f}</wpml:hoverTime></wpml:actionActuatorFuncParam></wpml:action>''')
    return f'''<wpml:actionGroup><wpml:actionGroupId>{index}</wpml:actionGroupId>
<wpml:actionGroupStartIndex>{index}</wpml:actionGroupStartIndex><wpml:actionGroupEndIndex>{index}</wpml:actionGroupEndIndex>
<wpml:actionGroupMode>sequence</wpml:actionGroupMode>
<wpml:actionTrigger><wpml:actionTriggerType>reachPoint</wpml:actionTriggerType></wpml:actionTrigger>
{''.join(actions)}</wpml:actionGroup>'''


def _wpml_archive(route: dict[str, Any]) -> bytes:
    points = route.get("waypoints") or []
    if len(points) < 2:
        raise ValueError("至少标记两个航点后才能导出 DJI WPML")
    planning = _planning(route)
    entry_points = [item for item in points if item.get("role") == "entry"]
    inspection_points = [item for item in points if item.get("role") != "entry"]
    if planning["entry_mode"] == "manual-hover":
        if len(entry_points) != 1 or points[0].get("role") != "entry":
            raise ValueError("人工悬停进入模式必须把唯一的安全入口点放在航线首位")
        if any(str(item.get("action") or "拍照") != "拍照" for item in inspection_points):
            raise ValueError("人工悬停进入模式要求入口点之后的每个巡检航点都执行拍照")
    speed = min(15.0, max(0.2, _number(route.get("speed_mps"), 3)))
    distance = _route_distance(route)
    duration = distance / speed if speed else 0
    positioning_type = "RTKBaseStation" if planning["georeference_rtk_count"] > 0 else "GPS"
    created = int(datetime.now(timezone.utc).timestamp() * 1000)
    mission_config = _wpml_mission_config(route)
    template_marks: list[str] = []
    wayline_marks: list[str] = []
    has_video = any(str(item.get("action")) == "录像" for item in points)
    for index, item in enumerate(points):
        lat, lon, ellipsoid_alt = _geo(route, item)
        relative_alt = ellipsoid_alt - planning["takeoff_reference_altitude"]
        heading = _wpml_heading(item, planning)
        turn = _wpml_turn()
        template_marks.append(f'''<Placemark><Point><coordinates>{lon:.10f},{lat:.10f}</coordinates></Point>
<wpml:index>{index}</wpml:index><wpml:ellipsoidHeight>{ellipsoid_alt:.3f}</wpml:ellipsoidHeight><wpml:height>{relative_alt:.3f}</wpml:height>
<wpml:useGlobalHeight>0</wpml:useGlobalHeight><wpml:useGlobalSpeed>1</wpml:useGlobalSpeed>
<wpml:useGlobalHeadingParam>0</wpml:useGlobalHeadingParam>{heading}
<wpml:useGlobalTurnParam>0</wpml:useGlobalTurnParam>{turn}<wpml:useStraightLine>1</wpml:useStraightLine>
<wpml:gimbalPitchAngle>{min(30.0, max(-90.0, _number(item.get("gimbal_pitch"), -45))):.2f}</wpml:gimbalPitchAngle></Placemark>''')
        wayline_marks.append(f'''<Placemark><Point><coordinates>{lon:.10f},{lat:.10f}</coordinates></Point>
<wpml:index>{index}</wpml:index><wpml:executeHeight>{relative_alt:.3f}</wpml:executeHeight><wpml:waypointSpeed>{speed:.2f}</wpml:waypointSpeed>
{heading}{turn}<wpml:useStraightLine>1</wpml:useStraightLine>
{_wpml_actions(index, item, has_video and index == len(points) - 1)}</Placemark>''')
    template = f'''<?xml version="1.0" encoding="UTF-8"?>
<kml xmlns="http://www.opengis.net/kml/2.2" xmlns:wpml="{WPML_NAMESPACE}"><Document>
<wpml:author>BridgeGuard</wpml:author><wpml:createTime>{created}</wpml:createTime><wpml:updateTime>{created}</wpml:updateTime>
{mission_config}<Folder><wpml:templateId>0</wpml:templateId><wpml:templateType>waypoint</wpml:templateType>
<wpml:waylineCoordinateSysParam><wpml:coordinateMode>WGS84</wpml:coordinateMode><wpml:heightMode>relativeToStartPoint</wpml:heightMode><wpml:positioningType>{positioning_type}</wpml:positioningType></wpml:waylineCoordinateSysParam>
<wpml:autoFlightSpeed>{speed:.2f}</wpml:autoFlightSpeed><wpml:globalHeight>{planning["takeoff_security_height"]:.2f}</wpml:globalHeight>
<wpml:gimbalPitchMode>manual</wpml:gimbalPitchMode><wpml:globalWaypointTurnMode>toPointAndStopWithDiscontinuityCurvature</wpml:globalWaypointTurnMode>
<wpml:globalUseStraightLine>1</wpml:globalUseStraightLine>{''.join(template_marks)}</Folder></Document></kml>'''.encode("utf-8")
    waylines = f'''<?xml version="1.0" encoding="UTF-8"?>
<kml xmlns="http://www.opengis.net/kml/2.2" xmlns:wpml="{WPML_NAMESPACE}"><Document>
{mission_config}<Folder><wpml:templateId>0</wpml:templateId><wpml:waylineId>0</wpml:waylineId>
<wpml:executeHeightMode>relativeToStartPoint</wpml:executeHeightMode><wpml:distance>{distance:.3f}</wpml:distance><wpml:duration>{duration:.3f}</wpml:duration>
<wpml:autoFlightSpeed>{speed:.2f}</wpml:autoFlightSpeed>{''.join(wayline_marks)}</Folder></Document></kml>'''.encode("utf-8")
    for payload in (template, waylines):
        ElementTree.fromstring(payload)
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("wpmz/template.kml", template)
        archive.writestr("wpmz/waylines.wpml", waylines)
    return buffer.getvalue()


def export_route(route: dict[str, Any], file_format: str) -> tuple[bytes, str, str]:
    fmt = file_format.lower()
    safe_name = re.sub(r"[^A-Za-z0-9_\-\u4e00-\u9fff]", "_", str(route.get("name") or "drone_route")).strip("_")
    if fmt == "json":
        return json.dumps(route, ensure_ascii=False, indent=2).encode("utf-8"), "application/json", f"{safe_name}.json"
    if fmt == "csv":
        stream = io.StringIO()
        fields = ["id", "name", "x", "y", "z", "latitude", "longitude", "altitude", "heading", "gimbal_pitch", "stay_seconds", "action", "role", "camera_orientation", "camera_target"]
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for item in route["waypoints"]:
            writer.writerow({key: item.get(key, "") for key in fields})
        return stream.getvalue().encode("utf-8-sig"), "text/csv", f"{safe_name}.csv"
    if fmt == "geojson":
        coordinates = [[lon, lat, alt] for lat, lon, alt in (_geo(route, item) for item in route["waypoints"])]
        result = {"type": "Feature", "properties": {"name": route.get("name"), "speed_mps": route.get("speed_mps")}, "geometry": {"type": "LineString", "coordinates": coordinates}}
        return json.dumps(result, ensure_ascii=False, indent=2).encode("utf-8"), "application/geo+json", f"{safe_name}.geojson"
    if fmt == "kml":
        return _kml_document(route), "application/vnd.google-earth.kml+xml", f"{safe_name}.kml"
    if fmt == "gpx":
        return _gpx_document(route), "application/gpx+xml", f"{safe_name}.gpx"
    if fmt == "wpl":
        lines = ["QGC WPL 110"]
        for index, item in enumerate(route["waypoints"]):
            lat, lon, alt = _geo(route, item)
            lines.append(f"{index}\t{1 if index == 0 else 0}\t3\t16\t0\t0\t0\t0\t{lat:.8f}\t{lon:.8f}\t{alt:.3f}\t1")
        return ("\n".join(lines) + "\n").encode("utf-8"), "text/plain", f"{safe_name}.waypoints"
    if fmt == "kmz":
        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
            archive.writestr("doc.kml", _kml_document(route))
        return buffer.getvalue(), "application/vnd.google-earth.kmz", f"{safe_name}.kmz"
    if fmt == "wpml":
        pending_review = not _planning(route)["flight_reference_confirmed"]
        review_suffix = "_待现场复核" if pending_review and "待现场复核" not in safe_name else ""
        return _wpml_archive(route), "application/vnd.google-earth.kmz", f"{safe_name}{review_suffix}_DJI_WPML.kmz"
    if fmt == "localpkg":
        pending_review = not _planning(route)["local_reference_confirmed"]
        review_suffix = "_待现场标定" if pending_review and "待现场标定" not in safe_name else ""
        return _local_mission_archive(route), "application/zip", f"{safe_name}{review_suffix}_BridgeGuard_LOCAL.zip"
    raise ValueError(f"暂不支持导出 {file_format} 格式")
