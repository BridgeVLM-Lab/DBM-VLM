"use strict";
Object.defineProperty(exports, "__esModule", { value: true });
exports.M4E_WIDE_CAMERA = void 0;
exports.m4eCameraTargetForPosition = m4eCameraTargetForPosition;
exports.m4eCameraMetrics = m4eCameraMetrics;
exports.m4eRouteBasis = m4eRouteBasis;
exports.estimateRouteCoverage = estimateRouteCoverage;
exports.generateM4ERoute = generateM4ERoute;
exports.M4E_WIDE_CAMERA = {
    profile: 'M4E_WIDE_24MM',
    name: 'Matrice 4E 广角相机 24 mm 等效',
    diagonalFovDeg: 84,
    imageWidthPx: 5280,
    imageHeightPx: 3956,
};
function add(a, b) {
    return [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
}
function subtract(a, b) {
    return [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
}
function multiply(vector, scalar) {
    return [vector[0] * scalar, vector[1] * scalar, vector[2] * scalar];
}
function dot(a, b) {
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}
function cross(a, b) {
    return [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ];
}
function normalize(vector, fallback) {
    const length = Math.hypot(...vector);
    return length > 1e-8 ? multiply(vector, 1 / length) : fallback;
}
function clamp(value, minimum, maximum) {
    return Math.min(maximum, Math.max(minimum, Number.isFinite(value) ? value : minimum));
}
function orthogonalPierBasis(verticalAxis, preferredAxis, preferredCross) {
    const projectedAxis = subtract(preferredAxis, multiply(verticalAxis, dot(preferredAxis, verticalAxis)));
    let sectionAxis = normalize(projectedAxis, Math.abs(verticalAxis[0]) < .85 ? [1, 0, 0] : [0, 0, 1]);
    let sectionCross = normalize(cross(sectionAxis, verticalAxis), preferredCross);
    if (dot(sectionCross, preferredCross) < 0)
        sectionCross = multiply(sectionCross, -1);
    sectionAxis = normalize(cross(verticalAxis, sectionCross), sectionAxis);
    return { sectionAxis, sectionCross };
}
function pierGeometries(planning) {
    const scale = Math.max(0.000001, planning.model_scale);
    if (planning.pier_instances?.length) {
        return planning.pier_instances.map((pier) => {
            const legacyBottom = [pier.center[0], pier.bottom_y, pier.center[2]];
            const legacyTop = [pier.center[0], pier.top_y, pier.center[2]];
            const bottomCenter = pier.bottom_center || legacyBottom;
            const topCenter = pier.top_center || legacyTop;
            const verticalAxis = normalize(pier.vertical_axis || subtract(topCenter, bottomCenter), [0, 1, 0]);
            const { sectionAxis, sectionCross } = orthogonalPierBasis(verticalAxis, normalize(pier.section_axis_vector, [1, 0, 0]), normalize(pier.section_cross_vector, [0, 0, 1]));
            return {
                source: pier,
                center: pier.centerline_origin || pier.center,
                bottomCenter,
                topCenter,
                verticalAxis,
                height: Math.max(.1, dot(subtract(topCenter, bottomCenter), verticalAxis)),
                sectionAxis,
                sectionCross,
                sectionAxisSize: Math.max(.1, pier.section_axis_size),
                sectionCrossSize: Math.max(.1, pier.section_cross_size),
                collisionRadius: Math.max(.1, pier.collision_radius),
            };
        });
    }
    const basis = m4eRouteBasis(planning);
    const height = Math.max(.5, planning.bridge_height_m) / scale;
    const section = Math.max(.5, planning.bridge_width_m) / scale;
    const verticalAxis = planning.route_pattern === 'pier-orbit'
        ? normalize(planning.axis_vector || [0, 1, 0], [0, 1, 0])
        : [0, 1, 0];
    const preferredCross = normalize(basis.outward, [0, 0, 1]);
    const { sectionAxis, sectionCross } = orthogonalPierBasis(verticalAxis, basis.secondary, preferredCross);
    return [{
            source: null,
            center: basis.center,
            bottomCenter: add(basis.center, multiply(verticalAxis, -height / 2)),
            topCenter: add(basis.center, multiply(verticalAxis, height / 2)),
            verticalAxis,
            height,
            sectionAxis,
            sectionCross,
            sectionAxisSize: section,
            sectionCrossSize: section,
            collisionRadius: section / Math.sqrt(2),
        }];
}
function m4eCameraTargetForPosition(position, planning) {
    const basis = m4eRouteBasis(planning);
    if (planning.route_pattern === 'pier-orbit') {
        if (planning.pier_instances?.length) {
            const pier = pierGeometries(planning).reduce((nearest, candidate) => {
                const nearestRelative = subtract(position, nearest.bottomCenter);
                const candidateRelative = subtract(position, candidate.bottomCenter);
                const nearestAxial = clamp(dot(nearestRelative, nearest.verticalAxis), 0, nearest.height);
                const candidateAxial = clamp(dot(candidateRelative, candidate.verticalAxis), 0, candidate.height);
                const nearestDistance = Math.hypot(...subtract(nearestRelative, multiply(nearest.verticalAxis, nearestAxial)));
                const candidateDistance = Math.hypot(...subtract(candidateRelative, multiply(candidate.verticalAxis, candidateAxial)));
                return candidateDistance < nearestDistance ? candidate : nearest;
            });
            const axial = clamp(dot(subtract(position, pier.bottomCenter), pier.verticalAxis), 0, pier.height);
            return add(pier.bottomCenter, multiply(pier.verticalAxis, axial));
        }
        const relative = subtract(position, basis.center);
        const axial = multiply(basis.axis, dot(relative, basis.axis));
        return add(basis.center, axial);
    }
    const relative = subtract(position, basis.origin);
    const along = dot(relative, basis.axis);
    const across = dot(relative, basis.secondary);
    return add(add(basis.origin, multiply(basis.axis, along)), multiply(basis.secondary, across));
}
function cameraAngles(position, target) {
    const direction = subtract(target, position);
    const horizontalDistance = Math.hypot(direction[0], direction[2]);
    return {
        heading: Math.atan2(direction[0], direction[2]) * 180 / Math.PI,
        pitch: Math.atan2(direction[1], Math.max(1e-8, horizontalDistance)) * 180 / Math.PI,
    };
}
function positionsForExtent(extent, spacing) {
    const safeExtent = Math.max(0.1, extent);
    const segmentCount = Math.max(1, Math.ceil(safeExtent / Math.max(0.05, spacing)));
    return Array.from({ length: segmentCount + 1 }, (_, index) => -safeExtent / 2 + safeExtent * index / segmentCount);
}
function m4eCameraMetrics(planning) {
    const aspect = exports.M4E_WIDE_CAMERA.imageWidthPx / exports.M4E_WIDE_CAMERA.imageHeightPx;
    const diagonalTangent = Math.tan(exports.M4E_WIDE_CAMERA.diagonalFovDeg * Math.PI / 360);
    const verticalTangent = diagonalTangent / Math.sqrt(aspect * aspect + 1);
    const horizontalTangent = verticalTangent * aspect;
    const distance = Math.max(0.2, Number(planning.stand_off_distance) || 2);
    const footprintWidth = 2 * distance * horizontalTangent;
    const footprintHeight = 2 * distance * verticalTangent;
    const overlapPhotoSpacing = Math.max(0.05, footprintHeight * (1 - clamp(planning.forward_overlap, 0, 95) / 100));
    const overlapLaneSpacing = Math.max(0.05, footprintWidth * (1 - clamp(planning.side_overlap, 0, 95) / 100));
    const manualSpacing = planning.spacing_mode === 'manual';
    return {
        horizontalFovDeg: Math.atan(horizontalTangent) * 360 / Math.PI,
        verticalFovDeg: Math.atan(verticalTangent) * 360 / Math.PI,
        footprintWidth,
        footprintHeight,
        gsdMmPx: footprintWidth * 1000 / exports.M4E_WIDE_CAMERA.imageWidthPx,
        overlapPhotoSpacing,
        overlapLaneSpacing,
        photoSpacing: manualSpacing ? Math.max(0.05, Number(planning.photo_spacing_m) || overlapPhotoSpacing) : overlapPhotoSpacing,
        laneSpacing: manualSpacing ? Math.max(0.05, Number(planning.lane_spacing_m) || overlapLaneSpacing) : overlapLaneSpacing,
    };
}
function m4eRouteBasis(planning) {
    const scale = Math.max(0.000001, planning.model_scale);
    const fallbackAxis = planning.route_axis === 'z' ? [0, 0, 1] : [1, 0, 0];
    const axis = normalize(planning.axis_vector || fallbackAxis, fallbackAxis);
    const rawNormal = normalize(planning.surface_normal || [0, -1, 0], [0, -1, 0]);
    const projectedNormal = subtract(rawNormal, multiply(axis, dot(rawNormal, axis)));
    let undersideNormal = normalize(projectedNormal, Math.abs(axis[1]) < .9 ? [0, -1, 0] : [0, 0, -1]);
    const crossAxis = normalize(cross(undersideNormal, axis), planning.route_axis === 'z' ? [-1, 0, 0] : [0, 0, 1]);
    undersideNormal = normalize(cross(axis, crossAxis), undersideNormal);
    const center = planning.route_center || [0, 0, 0];
    const halfWidth = Math.max(.25, planning.bridge_width_m / 2) / scale;
    const halfHeight = Math.max(.25, planning.bridge_height_m / 2) / scale;
    let outward = undersideNormal;
    let secondary = crossAxis;
    let origin = planning.surface_origin || add(center, multiply(undersideNormal, halfHeight));
    if (planning.inspection_surface === 'top') {
        outward = multiply(undersideNormal, -1);
        origin = add(center, multiply(outward, halfHeight));
    }
    else if (planning.inspection_surface === 'side-left') {
        outward = multiply(crossAxis, -1);
        secondary = undersideNormal;
        origin = add(center, multiply(outward, halfWidth));
    }
    else if (planning.inspection_surface === 'side-right') {
        outward = crossAxis;
        secondary = undersideNormal;
        origin = add(center, multiply(outward, halfWidth));
    }
    return { axis, secondary, outward, origin, center };
}
function routePlane(planning) {
    const length = Math.max(0.5, planning.bridge_length_m);
    const width = Math.max(0.5, planning.bridge_width_m);
    const height = Math.max(0.5, planning.bridge_height_m);
    const side = planning.inspection_surface.startsWith('side');
    return { length, secondary: side ? height : width, surfaceArea: length * (side ? height : width) };
}
function projectedCoordinates(point, planning) {
    const scale = Math.max(0.000001, planning.model_scale);
    const basis = m4eRouteBasis(planning);
    let cameraTarget = point.camera_target || [point.x, point.y, point.z];
    if (!point.camera_target && planning.inspection_surface === 'underside' && point.gimbal_pitch > 0) {
        const pitch = clamp(point.gimbal_pitch, 1, 35) * Math.PI / 180;
        const lookAhead = planning.stand_off_distance / Math.tan(pitch) / scale;
        const heading = point.heading * Math.PI / 180;
        cameraTarget = add(cameraTarget, multiply([Math.sin(heading), 0, Math.cos(heading)], lookAhead));
    }
    const relative = subtract(cameraTarget, basis.origin);
    return [dot(relative, basis.axis) * scale, dot(relative, basis.secondary) * scale];
}
function surfaceProfileOffset(planning, axisPosition, crossPosition) {
    const profile = planning.surface_profile;
    if (!profile?.axis_positions.length || !profile.cross_positions.length || !profile.offsets.length)
        return 0;
    const nearestIndex = (values, target) => values.reduce((best, value, index) => Math.abs(value - target) < Math.abs(values[best] - target) ? index : best, 0);
    const row = nearestIndex(profile.cross_positions, crossPosition);
    const column = nearestIndex(profile.axis_positions, axisPosition);
    const value = Number(profile.offsets[row]?.[column]);
    return Number.isFinite(value) ? value : 0;
}
function estimateRouteCoverage(route) {
    const planning = route.planning;
    const camera = m4eCameraMetrics(planning);
    const plane = routePlane(planning);
    const photoPoints = route.waypoints.filter((item) => item.action === '拍照' && item.role !== 'entry');
    if (planning.route_pattern === 'pier-orbit') {
        const scale = Math.max(0.000001, planning.model_scale);
        const piers = pierGeometries(planning);
        const angularCells = 72;
        const verticalCells = 24;
        let coveredCells = 0;
        let totalCells = 0;
        let surfaceArea = 0;
        piers.forEach((pier) => {
            const targetRadius = Math.max(.1, Math.hypot(pier.sectionAxisSize, pier.sectionCrossSize) * scale / 2);
            const height = Math.max(.1, pier.height * scale);
            surfaceArea += Math.PI * 2 * targetRadius * height;
            for (let row = 0; row < verticalCells; row += 1) {
                const elevation = pier.height * (row + .5) / verticalCells;
                for (let column = 0; column < angularCells; column += 1) {
                    totalCells += 1;
                    const angle = Math.PI * 2 * (column + .5) / angularCells;
                    const hit = photoPoints.some((point) => {
                        const target = point.camera_target;
                        if (!target)
                            return false;
                        const targetRelative = subtract(target, pier.bottomCenter);
                        const targetAxial = dot(targetRelative, pier.verticalAxis);
                        const targetRadial = subtract(targetRelative, multiply(pier.verticalAxis, targetAxial));
                        if (Math.hypot(...targetRadial) > .5 / scale)
                            return false;
                        const position = [point.x, point.y, point.z];
                        const pointAxial = dot(subtract(position, pier.bottomCenter), pier.verticalAxis);
                        const centerlinePoint = add(pier.bottomCenter, multiply(pier.verticalAxis, pointAxial));
                        const relative = subtract(position, centerlinePoint);
                        const pointAngle = Math.atan2(dot(relative, pier.sectionCross), dot(relative, pier.sectionAxis));
                        const angularDifference = Math.abs(Math.atan2(Math.sin(angle - pointAngle), Math.cos(angle - pointAngle)));
                        return angularDifference * targetRadius <= camera.footprintWidth / 2
                            && Math.abs(elevation - pointAxial) * scale <= camera.footprintHeight / 2;
                    });
                    if (hit)
                        coveredCells += 1;
                }
            }
        });
        const coveragePercent = photoPoints.length && totalCells ? coveredCells / totalCells * 100 : 0;
        const levelCount = piers.reduce((total, pier) => total + ((pier.height * scale <= 4.5) ? 3 : 4), 0);
        return {
            gsd_mm_px: Number(camera.gsdMmPx.toFixed(3)),
            footprint_width_m: Number(camera.footprintWidth.toFixed(3)),
            footprint_height_m: Number(camera.footprintHeight.toFixed(3)),
            photo_spacing_m: Number(camera.photoSpacing.toFixed(3)),
            lane_spacing_m: Number(camera.laneSpacing.toFixed(3)),
            coverage_percent: Number(coveragePercent.toFixed(1)),
            missed_area_m2: Number((surfaceArea * (1 - coveragePercent / 100)).toFixed(2)),
            surface_area_m2: Number(surfaceArea.toFixed(2)),
            photo_points: photoPoints.length,
            lane_count: levelCount,
            points_per_lane: Math.max(12, Math.round(photoPoints.length / Math.max(1, levelCount))),
        };
    }
    const longitudinal = planning.route_pattern !== 'transverse';
    const footprintAlong = longitudinal ? camera.footprintHeight : camera.footprintWidth;
    const footprintAcross = longitudinal ? camera.footprintWidth : camera.footprintHeight;
    const columns = 96;
    const rows = Math.max(24, Math.round(columns * plane.secondary / plane.length));
    let covered = 0;
    for (let row = 0; row < rows; row += 1) {
        const v = -plane.secondary / 2 + plane.secondary * (row + .5) / rows;
        for (let column = 0; column < columns; column += 1) {
            const u = -plane.length / 2 + plane.length * (column + .5) / columns;
            const hit = photoPoints.some((point) => {
                const [pointU, pointV] = projectedCoordinates(point, planning);
                const firstDistance = Math.abs(u - pointU);
                const secondDistance = Math.abs(v - pointV);
                return planning.route_pattern === 'transverse'
                    ? firstDistance <= footprintAcross / 2 && secondDistance <= footprintAlong / 2
                    : firstDistance <= footprintAlong / 2 && secondDistance <= footprintAcross / 2;
            });
            if (hit)
                covered += 1;
        }
    }
    const coveragePercent = photoPoints.length ? covered / (columns * rows) * 100 : 0;
    const lanes = positionsForExtent(plane.secondary, camera.laneSpacing).length;
    const perLane = positionsForExtent(plane.length, camera.photoSpacing).length;
    return {
        gsd_mm_px: Number(camera.gsdMmPx.toFixed(3)),
        footprint_width_m: Number(camera.footprintWidth.toFixed(3)),
        footprint_height_m: Number(camera.footprintHeight.toFixed(3)),
        photo_spacing_m: Number(camera.photoSpacing.toFixed(3)),
        lane_spacing_m: Number(camera.laneSpacing.toFixed(3)),
        coverage_percent: Number(coveragePercent.toFixed(1)),
        missed_area_m2: Number((plane.surfaceArea * (1 - coveragePercent / 100)).toFixed(2)),
        surface_area_m2: Number(plane.surfaceArea.toFixed(2)),
        photo_points: photoPoints.length,
        lane_count: lanes,
        points_per_lane: perLane,
    };
}
function waypoint(route, index, x, y, z, target, action = '拍照') {
    const orientation = cameraAngles([x, y, z], target);
    return {
        id: `auto-${Date.now()}-${index + 1}`,
        name: `自动航点 ${String(index + 1).padStart(3, '0')}`,
        x: Number(x.toFixed(4)),
        y: Number(y.toFixed(4)),
        z: Number(z.toFixed(4)),
        latitude: null,
        longitude: null,
        altitude: Number((route.origin_altitude + y * route.planning.model_scale).toFixed(3)),
        heading: Number(orientation.heading.toFixed(1)),
        gimbal_pitch: Number(clamp(orientation.pitch, -90, 30).toFixed(1)),
        stay_seconds: 0,
        action,
        role: action === '仅飞行' ? 'transition' : 'inspection',
        camera_orientation: 'auto',
        camera_target: target.map((value) => Number(value.toFixed(4))),
    };
}
function pointTuple(point) {
    return [point.x, point.y, point.z];
}
function orientedPierClearance(position, pier, axialPadding) {
    const relative = subtract(position, pier.bottomCenter);
    const axial = dot(relative, pier.verticalAxis);
    if (axial < -axialPadding || axial > pier.height + axialPadding)
        return Number.POSITIVE_INFINITY;
    const centerlinePoint = add(pier.bottomCenter, multiply(pier.verticalAxis, clamp(axial, 0, pier.height)));
    const sectionRelative = subtract(position, centerlinePoint);
    const axisOutside = Math.max(0, Math.abs(dot(sectionRelative, pier.sectionAxis)) - pier.sectionAxisSize / 2);
    const crossOutside = Math.max(0, Math.abs(dot(sectionRelative, pier.sectionCross)) - pier.sectionCrossSize / 2);
    return Math.hypot(axisOutside, crossOutside);
}
function segmentClearanceToPier(first, second, pier, scale) {
    const start = pointTuple(first);
    const end = pointTuple(second);
    const delta = subtract(end, start);
    const segmentLength = Math.hypot(...delta);
    const sampleStep = Math.max(.04, .12 / scale);
    const sampleCount = Math.min(400, Math.max(1, Math.ceil(segmentLength / sampleStep)));
    let clearance = Number.POSITIVE_INFINITY;
    for (let sample = 0; sample <= sampleCount; sample += 1) {
        const position = add(start, multiply(delta, sample / sampleCount));
        clearance = Math.min(clearance, orientedPierClearance(position, pier, .18 / scale));
    }
    return clearance;
}
function validatePierClearance(points, piers, scale) {
    const radialPadding = .25 / scale;
    for (let index = 0; index < points.length; index += 1) {
        for (const pier of piers) {
            if (orientedPierClearance(pointTuple(points[index]), pier, .18 / scale) < radialPadding) {
                throw new Error(`自动航点 ${index + 1} 进入桥墩安全包络，请增大离面距离后重试`);
            }
            if (index > 0 && segmentClearanceToPier(points[index - 1], points[index], pier, scale) < radialPadding) {
                throw new Error(`航段 ${index}–${index + 1} 与桥墩安全包络相交，请增大离面距离后重试`);
            }
        }
    }
}
function roundedPierOrbit(pier, clearance, spacing) {
    const halfAxis = pier.sectionAxisSize / 2;
    const halfCross = pier.sectionCrossSize / 2;
    const maximumSpacing = Math.max(.08, spacing);
    const points = [[0, halfCross + clearance]];
    let current = points[0];
    const line = (target) => {
        const start = current;
        const length = Math.hypot(target[0] - start[0], target[1] - start[1]);
        const segments = Math.max(1, Math.ceil(length / maximumSpacing));
        for (let index = 1; index <= segments; index += 1) {
            const progress = index / segments;
            points.push([
                start[0] + (target[0] - start[0]) * progress,
                start[1] + (target[1] - start[1]) * progress,
            ]);
        }
        current = target;
    };
    const arc = (center, startAngle, endAngle) => {
        const length = Math.abs(endAngle - startAngle) * clearance;
        const segments = Math.max(2, Math.ceil(length / maximumSpacing));
        for (let index = 1; index <= segments; index += 1) {
            const angle = startAngle + (endAngle - startAngle) * index / segments;
            points.push([center[0] + Math.cos(angle) * clearance, center[1] + Math.sin(angle) * clearance]);
        }
        current = points[points.length - 1];
    };
    line([halfAxis, halfCross + clearance]);
    arc([halfAxis, halfCross], Math.PI / 2, 0);
    line([halfAxis + clearance, -halfCross]);
    arc([halfAxis, -halfCross], 0, -Math.PI / 2);
    line([-halfAxis, -halfCross - clearance]);
    arc([-halfAxis, -halfCross], -Math.PI / 2, -Math.PI);
    line([-halfAxis - clearance, halfCross]);
    arc([-halfAxis, halfCross], Math.PI, Math.PI / 2);
    line([0, halfCross + clearance]);
    return points;
}
function pierCenterAt(pier, progress) {
    return add(pier.bottomCenter, multiply(pier.verticalAxis, pier.height * clamp(progress, 0, 1)));
}
function sectionPosition(pier, center, sectionPoint, outsideSign = 1) {
    return add(add(center, multiply(pier.sectionAxis, sectionPoint[0])), multiply(pier.sectionCross, sectionPoint[1] * outsideSign));
}
function generateM4ERoute(route) {
    const planning = route.planning;
    const camera = m4eCameraMetrics(planning);
    const scale = Math.max(0.000001, planning.model_scale);
    const length = Math.max(0.5, planning.bridge_length_m);
    const width = Math.max(0.5, planning.bridge_width_m);
    const height = Math.max(0.5, planning.bridge_height_m);
    const surface = planning.inspection_surface;
    const secondaryExtent = surface.startsWith('side') ? height : width;
    const primaryPositions = positionsForExtent(length, camera.photoSpacing);
    const lanePositions = positionsForExtent(secondaryExtent, camera.laneSpacing);
    const first = planning.route_pattern === 'transverse' ? lanePositions : primaryPositions;
    const second = planning.route_pattern === 'transverse' ? primaryPositions : lanePositions;
    const points = [];
    const basis = m4eRouteBasis(planning);
    if (planning.route_pattern === 'pier-orbit') {
        const piers = pierGeometries(planning).sort((firstPier, secondPier) => {
            const firstPosition = dot(subtract(firstPier.center, basis.center), basis.axis);
            const secondPosition = dot(subtract(secondPier.center, basis.center), basis.axis);
            return firstPosition - secondPosition;
        });
        const orbitClearance = (planning.stand_off_distance + .45) / scale;
        const orbitSpacing = camera.photoSpacing / scale;
        piers.forEach((pier, pierIndex) => {
            const heightMeters = Math.max(.5, pier.height * scale);
            const orbitCount = heightMeters <= 4.5 ? 3 : 4;
            const orbit = roundedPierOrbit(pier, orbitClearance, orbitSpacing);
            const outsideSign = dot(pier.sectionCross, basis.secondary) >= 0 ? 1 : -1;
            for (let level = 0; level < orbitCount; level += 1) {
                const levelProgress = .1 + .8 * level / (orbitCount - 1);
                const centerlineTarget = pierCenterAt(pier, levelProgress);
                orbit.forEach((sectionPoint) => {
                    const position = sectionPosition(pier, centerlineTarget, sectionPoint, outsideSign);
                    points.push({
                        x: position[0],
                        y: position[1],
                        z: position[2],
                        target: centerlineTarget,
                        action: '拍照',
                    });
                });
            }
            const nextPier = piers[pierIndex + 1];
            if (!nextPier)
                return;
            const nextOutsideSign = dot(nextPier.sectionCross, basis.secondary) >= 0 ? 1 : -1;
            const transitionProgress = .24;
            const extraClearance = .75 / scale;
            const currentTopCenter = pierCenterAt(pier, .9);
            const currentTransitionCenter = pierCenterAt(pier, transitionProgress);
            const nextTransitionCenter = pierCenterAt(nextPier, transitionProgress);
            const nextBottomCenter = pierCenterAt(nextPier, .1);
            const currentOrbitStart = [0, pier.sectionCrossSize / 2 + orbitClearance];
            const nextOrbitStart = [0, nextPier.sectionCrossSize / 2 + orbitClearance];
            const currentCorridor = [0, currentOrbitStart[1] + extraClearance];
            const nextCorridor = [0, nextOrbitStart[1] + extraClearance];
            const currentOutsideTop = sectionPosition(pier, currentTopCenter, currentCorridor, outsideSign);
            const currentOutsideLow = sectionPosition(pier, currentTransitionCenter, currentCorridor, outsideSign);
            const nextOutsideLow = sectionPosition(nextPier, nextTransitionCenter, nextCorridor, nextOutsideSign);
            const nextOrbitLow = sectionPosition(nextPier, nextBottomCenter, nextOrbitStart, nextOutsideSign);
            points.push({ x: currentOutsideTop[0], y: currentOutsideTop[1], z: currentOutsideTop[2], target: currentTopCenter, action: '仅飞行' }, { x: currentOutsideLow[0], y: currentOutsideLow[1], z: currentOutsideLow[2], target: currentTransitionCenter, action: '仅飞行' }, { x: nextOutsideLow[0], y: nextOutsideLow[1], z: nextOutsideLow[2], target: nextTransitionCenter, action: '仅飞行' }, { x: nextOrbitLow[0], y: nextOrbitLow[1], z: nextOrbitLow[2], target: nextBottomCenter, action: '仅飞行' });
        });
        validatePierClearance(points, piers, scale);
    }
    else {
        second.forEach((secondValue, lineIndex) => {
            const ordered = lineIndex % 2 ? [...first].reverse() : first;
            ordered.forEach((firstValue) => {
                const u = planning.route_pattern === 'transverse' ? secondValue : firstValue;
                const v = planning.route_pattern === 'transverse' ? firstValue : secondValue;
                const profileOffset = surface === 'underside' ? surfaceProfileOffset(planning, u, v) : 0;
                const position = add(add(add(add(basis.origin, multiply(basis.outward, planning.stand_off_distance / scale)), multiply(basis.outward, -profileOffset / scale)), multiply(basis.axis, u / scale)), multiply(basis.secondary, v / scale));
                points.push({ x: position[0], y: position[1], z: position[2], target: m4eCameraTargetForPosition(position, planning) });
            });
        });
    }
    if (points.length > 2000)
        throw new Error(`预计生成 ${points.length} 个航点，请降低重叠率或增大离面距离后重试`);
    const generated = {
        ...route,
        source_type: 'generated',
        waypoints: points.map((point, index) => waypoint(route, index, point.x, point.y, point.z, point.target, point.action)),
    };
    const coverage = estimateRouteCoverage(generated);
    return {
        ...generated,
        planning: {
            ...planning,
            finish_action: surface === 'underside' ? 'noAction' : planning.finish_action,
            coverage_summary: coverage,
            generated_at: new Date().toISOString(),
        },
    };
}
