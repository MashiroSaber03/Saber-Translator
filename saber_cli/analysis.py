"""Compact progress and on-demand page material for formal analysis."""

from itertools import groupby
import json

from saber_cli.client import staged_output, usage
from saber_cli.review import save_asset_view


def progress(state):
    for item in (state, state.get("draft", {})):
        for key in ("missingPages", "movedPages", "pendingPages"):
            if key in item:
                ranges = []
                for _, group in groupby(enumerate(item[key]), key=lambda pair: pair[1] - pair[0]):
                    pages = [n for i, n in group]
                    ranges.append(str(pages[0]) if len(pages) == 1 else f"{pages[0]}-{pages[-1]}")
                item[key] = ", ".join(ranges)
    return state


def read(client, args):
    if args.max_side is not None and (args.text_only or args.max_side < 1):
        usage("--max-side requires a positive size and image retrieval.")
    target = args.output.expanduser().absolute()
    with staged_output(target) as out:
        out.mkdir()
        state = client.call("getInsightDraft", arguments={
            "book_id": args.book_id, "pages": ",".join(args.pages),
        })
        pages = state.pop("pages")
        if not args.text_only:
            for page in pages:
                page.update(save_asset_view(client, page["assetId"], out / f'{page["pageNumber"]:04d}.png',
                                            max_side=args.max_side))
        (out / "pages.json").write_text(json.dumps(pages, ensure_ascii=False, indent=2), encoding="utf-8")
    return {"directory": str(target), "count": len(pages), **progress(state)}
