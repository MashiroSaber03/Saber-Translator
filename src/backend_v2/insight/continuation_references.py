"""Find each scene's character references in the book's own artwork."""

from __future__ import annotations

import asyncio
from collections.abc import Collection, Mapping, Sequence
from io import BytesIO
import re
from typing import Any

from sqlalchemy import select
from sqlalchemy.engine import Connection

from src.backend_v2.insight.provider_runtime import frozen_vlm_config
from src.backend_v2.serialization import canonical_json
from src.backend_v2.storage.schema import chapters, page_assets, pages
from src.shared.continuation_guide import pixel_box

SOURCE_PAGE_LIMIT = 6


def match_cast_names(
    requested: Sequence[str], characters: Mapping[str, Sequence[str]],
    *, with_reference: Collection[str] = (),
) -> dict[str, str]:
    """Resolve canonical names, explicit aliases and unambiguous CJK given names."""
    canonical = {name.casefold(): name for name in characters}
    matches = {}
    for original in requested:
        key = original.casefold()
        exact = canonical.get(key)
        if exact and key in with_reference:
            matches[key] = exact
            continue
        candidates = [
            name for name, aliases in characters.items()
            if any(key == alias.casefold() for alias in aliases)
        ]
        if exact:
            # An explicit alias can identify a user-supplied reference for an
            # analysis profile that does not have a reference of its own yet.
            supplied = [name for name in candidates if name.casefold() in with_reference]
            matches[key] = supplied[0] if len(supplied) == 1 else exact
            continue
        if not candidates and re.fullmatch(r"[\u3400-\u9fff]{2,}", key):
            candidates = [name for name in characters if name.endswith(key)]
        if len(candidates) == 1:
            matches[key] = candidates[0]
    return matches


def original_source_pages(connection: Connection, book_id: str) -> list[dict[str, Any]]:
    rows = connection.execute(
        select(pages.c.id, page_assets.c.asset_id)
        .join(pages, pages.c.id == page_assets.c.page_id)
        .join(chapters, chapters.c.id == pages.c.chapter_id)
        .where(chapters.c.book_id == book_id, page_assets.c.role == "source")
        .order_by(chapters.c.ordinal, pages.c.ordinal)
        .select_from(page_assets)
    )
    return [
        {"pageNumber": ordinal, "pageId": row.id, "assetId": row.asset_id}
        for ordinal, row in enumerate(rows, 1)
    ]


def source_reference_pages(
    connection: Connection, book_id: str, selected_assets: Sequence[str],
    *, through_page: int | None = None, scene_pages: Sequence[int] = (),
) -> list[dict[str, Any]]:
    indexed = {
        page["pageNumber"]: page
        for page in original_source_pages(connection, book_id)
        if through_page is None or page["pageNumber"] <= through_page
    }
    if scene_pages:
        return [indexed[number] for number in scene_pages if number in indexed][:SOURCE_PAGE_LIMIT]
    anchors = [number for number, page in indexed.items() if page["assetId"] in selected_assets]
    if anchors:
        # A neighbouring panel can show the same outfit without an overlapping cast.
        numbers = sorted(indexed, key=lambda number: (
            min(abs(number - anchor) for anchor in anchors), -number,
        ))[:SOURCE_PAGE_LIMIT]
    else:
        numbers = list(indexed)[-SOURCE_PAGE_LIMIT:]
    return [indexed[number] for number in sorted(numbers)]


def scene_source_numbers(
    analyses: Sequence[Mapping[str, Any]], descriptions: Sequence[str], through_page: int | None,
    *, known_outfit_pages: Sequence[int] = (),
) -> list[int]:
    def terms(text: str) -> set[str]:
        words = set(re.findall(r"[a-z0-9]{3,}", text.casefold()))
        for phrase in re.findall(r"[\u3400-\u9fff\u3040-\u30ff]+", text):
            words.update(phrase[i:i + 2] for i in range(len(phrase) - 1))
        return words

    query = terms(" ".join(descriptions))
    ranked = []
    for page in analyses:
        number = page["pageNumber"]
        if through_page is None or number <= through_page:
            hits = len(query & terms(canonical_json(page["analysis"])))
            if hits:
                ranked.append((hits, number))
    known = list(dict.fromkeys(
        number for number in known_outfit_pages if through_page is None or number <= through_page
    ))[:SOURCE_PAGE_LIMIT // 2]
    ranked_pages = [number for _, number in sorted(ranked, reverse=True)]
    return list(dict.fromkeys(known + ranked_pages))[:SOURCE_PAGE_LIMIT]


def find_character_regions(
    *,
    images: Sequence[bytes],
    page_numbers: Sequence[int],
    characters: Sequence[str],
    scene: Mapping[str, Any],
    config: Mapping[str, Any],
) -> list[dict[str, Any]]:
    from src.core.manga_insight.vlm_client import VLMClient
    from src.shared.openai_execution import OpenAICompatibleBusinessRetryableError, parse_json_block_from_text

    # Printed folios, filenames and book ordinals can all differ. Only the caller knows the mapping.
    sources = {f"REF{i}": number for i, number in enumerate(page_numbers, 1)}
    prompt = (
        "从给定漫画原图中找出当前续写场景的角色造型参考。"
        "结合人物档案、发型、发饰和上下文认人，再按当前场景要求选择服装。"
        "若明确要求换装，只在能确认相应服装时返回，保留已辨认角色的特征。"
        "对每位目标人物，在所有给出的画格中选择一处能同时看清脸和当时上装的区域。"
        "未画出下装时，可按可见的上装确认，但不能把不同的上装当成同一套服装。"
        "优先单独画格或无遮挡区域，框紧目标本人，避免包含邻人的头发、脸、服装或对白。"
        "若只能看到远景、无法区分人物或衣服属于另一场景，省略该人物。"
        "每人最多选一次，保留给定的确切角色名。坐标以原整页为准，"
        "左上(0,0)、右下(1000,1000)，box 为左、上、右、下。\n"
        '输出 JSON {"references":[{"image":"REF1","name":"角色名","appearance":"本场服装及辨认细节",'
        '"box":[左,上,右,下]}]}。image 使用对应图片前的标签，忽略画面里的页码。没有合适的参考时返回空数组。\n'
        + canonical_json({"characters": characters, "opening": scene})
    )
    client = VLMClient(frozen_vlm_config(config))

    def parse(text: str) -> list[dict[str, Any]]:
        try:
            return validated_regions(parse_json_block_from_text(text), characters, sources)
        except (ValueError, TypeError) as exc:
            raise OpenAICompatibleBusinessRetryableError(f"角色参考解析失败：{exc}") from exc

    return asyncio.run(client.analyze_images(images, prompt, labels=list(sources), parser=parse))


def validated_regions(
    result: Mapping[str, Any], characters: Sequence[str], sources: Mapping[str, int],
) -> list[dict[str, Any]]:
    if not isinstance(result, Mapping) or not isinstance(result.get("references"), list):
        raise ValueError("原作参考结果缺少 references")
    remaining = set(characters)
    regions = []
    for reference in result["references"]:
        if not isinstance(reference, Mapping):
            raise ValueError("原作参考必须包含角色、造型和框选区域")
        source = reference.get("image")
        name = reference.get("name")
        box = reference.get("box")
        appearance = reference.get("appearance")
        if not isinstance(source, str) or source not in sources:
            raise ValueError("原作参考图片标签无效")
        if not isinstance(name, str) or name not in remaining:
            raise ValueError("原作参考角色无效或重复")
        if (
            not isinstance(box, list)
            or len(box) != 4
            or any(type(value) not in {int, float} or not 0 <= value <= 1000 for value in box)
            or not (box[0] < box[2] and box[1] < box[3])
            or not isinstance(appearance, str)
            or not appearance.strip()
        ):
            raise ValueError("原作参考的造型描述或框选无效")
        remaining.remove(name)
        regions.append({
            "name": name, "pageNumber": sources[source],
            "appearance": appearance.strip(), "box": box,
        })
    return regions


def crop_character_reference(image_bytes: bytes, box: Sequence[float]) -> bytes:
    from PIL import Image, ImageOps

    with Image.open(BytesIO(image_bytes)) as input_image:
        image = ImageOps.exif_transpose(input_image)
        with image.crop(pixel_box(box, image.size)).convert("RGB") as crop:
            output = BytesIO()
            crop.save(output, format="PNG")
    return output.getvalue()
