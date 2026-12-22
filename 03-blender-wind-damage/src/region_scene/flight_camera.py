"""Settings shared by the regional renderer and the dataset entry points."""

import math


HORIZONTAL_FOV_DEG = 60.0


def ground_width(height):
    return 2 * height * math.tan(math.radians(HORIZONTAL_FOV_DEG / 2))


def validate_flight_height(height, terrain_size):
    if height is None:
        return
    if not math.isfinite(height) or height <= 0:
        raise ValueError('촬영 고도는 지면 기준 양수여야 합니다.')
    if not 16 < ground_width(height) <= terrain_size:
        raise ValueError('촬영 고도에 맞게 장면 크기(--size)를 늘리거나 고도를 조정하세요.')


def camera_under_building(prepared, height):
    from shapely.geometry import Point, shape

    center = Point(0, 0)
    return any(
        not building.get('above_ground_model_excluded')
        and building.get('model_vertical_extent_m', building['estimated_height_m']) >= height
        and shape(building['footprint']).covers(center)
        for building in prepared['buildings']
    )
