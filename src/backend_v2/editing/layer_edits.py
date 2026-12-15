"""Translate the public, page-local editing vocabulary into PhotoCraft commands."""

from io import BytesIO
from pathlib import Path
import re

from PIL import Image, ImageOps

from src.backend_v2.api.request_helpers import required_integer, required_string


def _number(value, minimum: float, maximum: float, name: str) -> None:
    if type(value) not in (int, float) or not minimum <= value <= maximum:
        raise ValueError(f"{name} must be a number in [{minimum}, {maximum}]")


def _layer_id(edit: dict, key: str = "layerId") -> int | str:
    if edit.get(key) == "last":
        return "last"
    return required_integer(edit, key, minimum=1, maximum=2**64 - 1)


def _fields(edit: dict, allowed: set[str]) -> dict:
    fields = {k: v for k, v in edit.items() if k not in ("op", "layerId")}
    if unknown := fields.keys() - allowed:
        raise ValueError(f"{edit['op']}: unknown fields: {', '.join(sorted(unknown))}")
    if "color" in fields and (not isinstance(fields["color"], str) or not re.fullmatch(r"#[0-9a-fA-F]{6}", fields["color"])):
        raise ValueError("color must be #RRGGBB")
    for key in ("name", "blend", "newLayer"):
        if key in fields:
            required_string(fields, key)
    for key in ("visible", "clipped", "erase", "fauxBold", "fauxItalic", "underline"):
        if key in fields and not isinstance(fields[key], bool):
            raise ValueError(f"{key} must be a boolean")
    for key in ("opacity", "fill", "hardness"):
        if key in fields:
            _number(fields[key], 0, 1, key)
    return fields


def _range(value, *, insertion=False) -> list[int]:
    if (not isinstance(value, list) or len(value) != 2
            or not all(type(x) is int for x in value)
            or not 0 <= value[0] <= value[1] < 2**64 or (not insertion and value[0] == value[1])):
        raise ValueError("range must be [start, end) in Unicode characters")
    return value


def _point(point, width, height):
    if not isinstance(point, list) or len(point) != 2:
        raise ValueError("each point must be [x, y]")
    _number(point[0], 0, width, "x")
    _number(point[1], 0, height, "y")


def _paint_commands(edit: dict, width: int, height: int) -> list[dict]:
    fields = _fields(edit, {"newLayer", "size", "points", "color", "opacity", "hardness", "erase"})
    if ("layerId" in edit) == ("newLayer" in fields):
        raise ValueError("paint requires either layerId or newLayer")
    if "newLayer" in fields:
        if fields.get("erase"):
            raise ValueError("erase requires an existing raster layer")
        target = dict(id="layer.new.layer", params={"name": fields.pop("newLayer")})
    else:
        target = dict(id="layer.select", params={"layer": _layer_id(edit)})
    _number(fields.get("size"), 0.5, 512, "size")
    points = fields.get("points")
    if not isinstance(points, list) or not 1 <= len(points) <= 1024:
        raise ValueError("paint requires 1 to 1024 points")
    for point in points:
        _point(point, width, height)
    if not fields.get("erase") and "color" not in fields:
        raise ValueError("paint requires a color")
    return [target, dict(id="paint.stroke", params=fields)]


def _registered_command(edit: dict) -> dict:
    """The native registry owns the page command allowlist and its target rules."""
    fields = _fields(edit, {"command", "params"})
    name = required_string(fields, "command")
    params = fields.get("params", {})
    if not isinstance(params, dict) or params.keys() & {"layer", "layers", "addTo", "coalesce"}:
        raise ValueError("params must be an object without layer, layers, addTo or coalesce. Use layerId.")
    if "path" in params and not isinstance(params["path"], dict):
        raise ValueError("path must be a vector path object")
    if name in ("type.create", "type.setStyle"):
        if "fontId" in params:
            required_string(params, "fontId")
        if params.keys() & {"font", "postscriptName", "runs"}:
            raise ValueError("select a font using fontId from listEditorFonts")
        if "range" in params:
            _range(params["range"])
    if name == "type.create":
        required_string(params, "text")
    if name == "style.presets.apply" and "recipe" in params:
        from src.backend_v2.editing.style_imitation import validate_style_recipe

        params = {**params, "recipe": validate_style_recipe(params["recipe"])}
    if "layerId" in edit:
        params = {**params, "layer": _layer_id(edit)}
    return dict(id=name, params=params, registered=True)


def _transform(edit: dict, width: int, height: int) -> dict:
    fields = _fields(edit, {"scaleX", "scaleY", "rotate", "matrix", "quad", "asSmartCopy"})
    if "quad" in fields:
        points = fields["quad"]
        if fields.keys() - {"quad", "asSmartCopy"} or not isinstance(points, list) or len(points) != 4:
            raise ValueError("quad requires four destination corners, starting at top left")
        for point in points:
            _point(point, width, height)
        if "asSmartCopy" in fields and fields["asSmartCopy"] is not True:
            raise ValueError("only specify asSmartCopy:true to keep the original text and transform a copy")
    elif "matrix" in fields:
        matrix = fields["matrix"]
        if len(fields) != 1 or not isinstance(matrix, list) or len(matrix) != 6:
            raise ValueError("matrix must be [a,b,c,d,tx,ty] without other transform options")
        for value, bound in zip(matrix, (4, 4, 4, 4, width * 4, height * 4)):
            _number(value, -bound, bound, "matrix")
    else:
        if not fields or "asSmartCopy" in fields:
            raise ValueError("use scaleX, scaleY, rotate, matrix or quad")
        for key in ("scaleX", "scaleY"):
            if key in fields:
                _number(fields[key], 1, 400, key)
        if "rotate" in fields:
            _number(fields["rotate"], -360, 360, "rotate")
    return fields


def layer_commands(edits: list[dict], width: int, height: int, *, root: Path,
                   image: bytes | None = None, preview: bool = False) -> list[dict]:
    """Translate convenience edits and scope registry calls to this page."""
    if len(edits) > 64 or not edits and not preview:
        raise ValueError("edits must contain 1 to 64 layer edits")
    has_place = any(isinstance(e, dict) and e.get("op") == "place" for e in edits)
    if has_place != (image is not None):
        raise ValueError("place requires an image upload, and image is only used with place")
    if image is not None:
        # Only the server-created PNG path reaches the engine, never a client path or embedded link.
        try:
            with Image.open(BytesIO(image), formats=("PNG", "JPEG", "WEBP")) as source:
                ImageOps.exif_transpose(source, in_place=True)
                source.convert("RGBA").save(root / "placed.png")
        except (Image.DecompressionBombError, OSError) as exc:
            raise ValueError("place requires a readable PNG, JPEG or WebP") from exc
    commands = []
    for edit in edits:
        if not isinstance(edit, dict):
            raise ValueError("each layer edit must be an object")
        op = required_string(edit, "op")
        if op == "command":
            commands.append(_registered_command(edit))
            continue
        if op == "place":
            fields = _fields(edit, {"center", "scale", "name"})
            if "layerId" in edit:
                raise ValueError("place creates a new layer")
            if "center" in fields:
                _point(fields["center"], width, height)
            if "scale" in fields:
                _number(fields["scale"], 1, 400, "scale")
            name = fields.pop("name", None)
            commands.append(dict(id="file.placeEmbedded", params=dict(
                path=str(root / "placed.png"), smartObject=True, frame=False, **fields,
            )))
            if name:
                commands.append(dict(id="layer.setProps", params={"layer": "last", "name": name}))
            continue
        if op == "create":
            fields = _fields(edit, {"name", "kind"})
            required_string(fields, "name")
            kind = fields.pop("kind", "raster")
            if kind not in ("raster", "group") or "layerId" in edit:
                raise ValueError("create expects a raster or group and no layerId")
            commands.append(dict(id="layer.new.group" if kind == "group" else "layer.new.layer", params=fields))
            continue
        if op == "paint":
            commands.extend(_paint_commands(edit, width, height))
            continue

        layer = _layer_id(edit)
        if op == "set":
            fields = _fields(edit, {"name", "visible", "opacity", "fill", "blend", "clipped"})
            if not fields:
                raise ValueError("set requires a layer property")
            command = "layer.setProps"
        elif op == "move":
            fields = _fields(edit, {"dx", "dy"})
            for key, limit in (("dx", width), ("dy", height)):
                required_integer(fields, key, minimum=-limit, maximum=limit)
            command = "layer.translate"
        elif op == "transform":
            fields = _transform(edit, width, height)
            command = "edit.transform"
        elif op == "effect":
            fields = _fields(edit, {"index", "kind", "params"})
            required_integer(fields, "index", minimum=0)
            required_string(fields, "kind")
            if not isinstance(fields.get("params"), dict) or not fields["params"]:
                raise ValueError("effect requires the properties to change in params")
            command = "saber.effect"
        elif op == "reorder":
            fields = _fields(edit, {"target", "position"})
            _layer_id(fields, "target")
            if fields.get("position") not in ("above", "below", "into"):
                raise ValueError("position must be above, below or into")
            command = "layer.moveTo"
        elif op in ("duplicate", "delete"):
            fields = _fields(edit, {"name"} if op == "duplicate" else set())
            command = "layer." + op
        elif op == "replace":
            fields = _fields(edit, {"range", "text"})
            start, end = _range(fields.get("range"), insertion=True)
            if not isinstance(fields.get("text"), str):
                raise ValueError("text must be a string")
            fields = {"replace": {"start": start, "end": end, "text": fields["text"]}}
            command = "type.edit"
        elif op == "style":
            fields = _fields(edit, {"range", "size", "color", "tracking", "verticalOrientation",
                                    "fauxBold", "fauxItalic", "underline"})
            if not fields.keys() - {"range"}:
                raise ValueError("style requires a text property")
            if "range" in fields:
                _range(fields["range"])
            if "size" in fields:
                _number(fields["size"], 1, 1296, "size")
            if "tracking" in fields:
                required_integer(fields, "tracking", minimum=-1000, maximum=10000)
            if fields.get("verticalOrientation", "auto") not in ("auto", "combined", "upright"):
                raise ValueError("invalid verticalOrientation")
            command = "type.setStyle"
        else:
            raise ValueError(f"unsupported layer edit: {op}")
        commands.append(dict(id=command, params={"layer": layer, **fields}))
    return commands
