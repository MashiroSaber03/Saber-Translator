"""A local backup of one editable page. The native project owns the artwork and user mask."""

from dataclasses import dataclass
from io import BytesIO
import json
from zipfile import BadZipFile, ZIP_STORED, ZipFile

from PIL import Image

EDITOR_UPLOAD_LIMIT = 128 * 1024 * 1024


@dataclass(frozen=True)
class PageCheckpoint:
    document: dict
    project: bytes
    source_revision: int
    detection_state: str
    text_mask: bytes | None

    def encode(self) -> bytes:
        stream = BytesIO()
        with ZipFile(stream, "w") as archive:
            archive.writestr("page.pcraft", self.project)
            archive.writestr("page.json", json.dumps({
                "sourceRevision": self.source_revision, "detectionState": self.detection_state,
                "document": self.document,
            }, ensure_ascii=False))
            if self.text_mask is not None:
                archive.writestr("text-mask.png", self.text_mask)
        if stream.tell() > EDITOR_UPLOAD_LIMIT:
            raise ValueError("备份超过 128 MiB 恢复上限，请先减少图层或素材大小")
        return stream.getvalue()

    @classmethod
    def decode(cls, data: bytes) -> "PageCheckpoint":
        try:
            with ZipFile(BytesIO(data)) as archive:
                # Checkpoints only wrap already encoded files, never extract client paths.
                if any(f.compress_type != ZIP_STORED or f.flag_bits & 1 for f in archive.infolist()):
                    raise ValueError("请使用 Saber 原始备份文件")
                meta = json.loads(archive.read("page.json"))
                project = archive.read("page.pcraft")
                mask = archive.read("text-mask.png") if "text-mask.png" in archive.namelist() else None
            doc = meta["document"]
            if (not isinstance(doc, dict) or not isinstance(doc.get("isManuallyAnnotated"), bool)
                    or type(meta["sourceRevision"]) is not int
                    or meta["detectionState"] not in ("processed", "unprocessed")):
                raise ValueError("备份缺少有效的页面或检测信息")
            return cls(doc, project, meta["sourceRevision"], meta["detectionState"], mask)
        except (BadZipFile, KeyError, TypeError, json.JSONDecodeError) as error:
            raise ValueError("无效的 Saber 页面备份") from error

    def validate_mask(self, size: tuple[int, int]) -> None:
        if self.text_mask is None:
            return
        try:
            with Image.open(BytesIO(self.text_mask), formats=("PNG",)) as mask:
                if mask.size != size or mask.mode != "L" or mask.n_frames != 1:
                    raise ValueError("备份中的文字掩膜与本页不匹配")
                mask.load()
        except OSError as error:
            raise ValueError("备份中的文字掩膜损坏") from error
