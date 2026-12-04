"""Deterministic map generation and bounded JSON/CSV exchange."""

import csv
import io
import json
from random import Random

from .tsp import Instance, MAX_LOCATIONS, MIN_LOCATIONS

MAX_MAP_BYTES = 64 * 1024
BASIC = Instance(((48, 48), (11, 17), (18, 72), (40, 87), (72, 80), (88, 58), (80, 19), (57, 10)))


def random_map(size: int, seed: int) -> Instance:
    if not MIN_LOCATIONS <= size <= MAX_LOCATIONS:
        raise ValueError("Generate between 5 and 200 total locations.")
    rng = Random(seed)
    return Instance(tuple((round(rng.uniform(5, 95), 2), round(rng.uniform(5, 95), 2)) for _ in range(size)))


def remove_location(instance: Instance, location: int) -> Instance:
    remaining = instance.points[:location] + instance.points[location + 1:]
    if instance.depot == location:
        depot = 0 if remaining else None
    else:
        depot = instance.depot - (location < instance.depot)
    return Instance(remaining, depot)


def export_map(instance: Instance, extension: str) -> str:
    if extension == "json":
        return json.dumps({"version": 1, "depot": instance.depot, "points": instance.points}, indent=2)
    if extension == "csv":
        stream = io.StringIO(newline="")
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(("x", "y", "depot"))
        writer.writerows((x, y, int(i == instance.depot)) for i, (x, y) in enumerate(instance.points))
        return stream.getvalue()
    raise ValueError("Use JSON or CSV for map export.")


def import_map(payload: bytes, extension: str) -> Instance:
    if len(payload) > MAX_MAP_BYTES:
        raise ValueError("Map files must be at most 64 KiB.")
    try:
        content = payload.decode("utf-8-sig")
        if extension == "json":
            data = json.loads(content)
            if not isinstance(data, dict) or data.get("version") != 1:
                raise ValueError("Use a version 1 Route Lab JSON file.")
            if not isinstance(data.get("points"), list) or "depot" not in data:
                raise ValueError("JSON requires a points list and a depot field.")
            points, depot = data["points"], data["depot"]
            if not points and depot is not None:
                raise ValueError("An empty map must use a null depot.")
            return Instance(tuple(points), depot)
        if extension != "csv":
            raise ValueError("Use JSON or CSV for map import.")
        reader = csv.DictReader(io.StringIO(content, newline=""), strict=True)
        if reader.fieldnames != ["x", "y", "depot"]:
            raise ValueError("CSV requires the header x,y,depot.")
        points, depots = [], []
        for i, row in enumerate(reader):
            if i == MAX_LOCATIONS:
                raise ValueError("A map can have at most 200 locations.")
            if None in row or any(value is None for value in row.values()) or row["depot"] not in {"0", "1"}:
                raise ValueError("Each CSV row needs two coordinates and a depot flag of 0 or 1.")
            points.append((float(row["x"]), float(row["y"])))
            if row["depot"] == "1":
                depots.append(i)
        if len(depots) != int(bool(points)):
            raise ValueError("A nonempty map must have exactly one depot.")
        return Instance(tuple(points), depots[0] if depots else None)
    except (UnicodeDecodeError, csv.Error, json.JSONDecodeError, RecursionError) as exc:
        raise ValueError("The map file is malformed. Use an exported UTF-8 JSON or CSV map.") from exc
