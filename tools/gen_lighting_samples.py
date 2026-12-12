# -*- coding: utf-8 -*-
"""按词表里的 sp 提示词批量生成样张缩略图（调用 mcode-tools 的 generate_image）。

用法（用 ComfyUI 自带 python，需要 Pillow）：
    python tools/gen_lighting_samples.py            # 生成所有缺图的条目
    python tools/gen_lighting_samples.py --dry      # 只列出要生成什么

每条只生成一次：目标 webp 已存在就跳过，所以中断后重跑会接着做。
原始下载放在 ui/assets/lighting/_raw/（已进 .gitignore），成品是 512x512 的 webp。

接口有频率限制：每批之间歇一分钟以上，撞到限流就在本批内退避重试，
只重试没拿到的那些，不会重复生成已经成功的图。
"""

from __future__ import annotations

import json
import pathlib
import re
import shutil
import subprocess
import sys
import time
import urllib.request

ROOT = pathlib.Path(__file__).resolve().parents[1]
CATALOG = ROOT / "ui" / "lighting_catalog.json"
ASSETS = ROOT / "ui" / "assets" / "lighting"
RAW = ASSETS / "_raw"
TOOL = "connector__matrix__generate_image"
BATCH = 10            # 工具单次最多 10 个请求
SIZE = 512            # 成品边长
GAP_S = 65            # 两批之间的间隔（接口按分钟限流）
RETRIES = 4           # 单批内的重试次数
MCODE = shutil.which("mcode-tools") or str(pathlib.Path.home() / ".minimax" / "bin" / "mcode-tools.cmd")


def log(msg: str) -> None:
    line = time.strftime("%H:%M:%S ") + msg
    print(line, flush=True)
    with open(RAW / "gen.log", "a", encoding="utf-8") as fh:
        fh.write(line + "\n")


def run_json(args: list[str], timeout: int = 900) -> dict:
    # 中文 Windows 的默认编码是 GBK，mcode-tools 的输出里有它解不了的字符会直接抛异常
    proc = subprocess.run(
        [MCODE, *args], capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=timeout,
    )
    text = (proc.stdout or "").strip()
    start = text.find("{")
    if proc.returncode != 0 or start < 0:
        raise RuntimeError(f"退出码 {proc.returncode}: {(proc.stderr or text).strip()[:300]}")
    return json.loads(text[start:])


def download(node_id: str, dest: pathlib.Path) -> None:
    info = run_json(["get_asset_url", node_id], timeout=180)
    url = info.get("download_url")
    if not url:
        raise RuntimeError(f"没有 download_url: {info}")
    request = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(request, timeout=300) as response:
        dest.write_bytes(response.read())


def to_webp(src: pathlib.Path, dest: pathlib.Path) -> None:
    from PIL import Image

    with Image.open(src) as image:
        image = image.convert("RGB")
        width, height = image.size
        side = min(width, height)
        left = (width - side) // 2
        top = (height - side) // 2
        image = image.crop((left, top, left + side, top + side)).resize((SIZE, SIZE), Image.LANCZOS)
        dest.parent.mkdir(parents=True, exist_ok=True)
        image.save(dest, "WEBP", quality=82, method=6)


def _base_name(file_name) -> str:
    """资产库遇到重名文件会在扩展名前补 " (N)"，去掉序号才能和请求的 id 对上。"""
    stem = str(file_name or "").rsplit(".", 1)[0]
    return re.sub(r"\s*\(\d+\)$", "", stem)


def request_batch(batch: list[dict]) -> tuple[dict, list[str], str, list[str]]:
    """发一批请求，返回（id → node_id, 明确失败的 id, 失败原因摘要, 对不上号的 id）。

    只有服务端明确拒绝的条目（限流、额度）才值得重发；既不在成功列表、也不在失败列表里的
    条目只记一次日志、不再重发——重发只会让服务端多生成一张图，白白消耗额度。
    """
    payload = {"requests": [
        {
            "prompt": item["sp"],
            "aspect_ratio": "1:1",
            "area": "1K",
            "output_format": "jpeg",
            "output_file": item["id"] + ".jpg",
        }
        for item in batch
    ]}
    args_file = RAW / "args.json"
    args_file.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    try:
        result = run_json(["connector", "call", TOOL, "--args-file", str(args_file)])
    except Exception as error:
        # 整个调用就被拒（工具级限流等），一条都没生成，全部可以重发
        return {}, [item["id"] for item in batch], str(error)[:200], []

    wanted = {item["id"] for item in batch}
    generated: dict[str, str] = {}
    stray: list[str] = []
    for entry in result.get("success_items") or []:
        name = _base_name(entry.get("file_name"))
        if name in wanted:
            generated[name] = str(entry.get("node_id") or "")
        else:
            stray.append(str(entry.get("file_name")))

    failed: list[str] = []
    for entry in result.get("failed_items") or []:
        index = entry.get("index")
        if isinstance(index, int) and 0 <= index < len(batch):
            failed.append(batch[index]["id"])

    unmatched = [item["id"] for item in batch if item["id"] not in generated and item["id"] not in failed]
    reason = ""
    if not generated and not failed:
        reason = (str(result.get("summary") or "") + " " + json.dumps(result.get("failed_items") or [], ensure_ascii=False))[:300]
    if stray:
        log(f"    返回了不属于本批的文件名：{stray}")
    return generated, failed, reason, unmatched


def run_batch(batch: list[dict]) -> list[dict]:
    """跑完一批，返回这批里最终没拿到缩略图的条目。

    每个 id 只向服务端请求到拿到 node_id 为止；之后只重试下载/转码，不再重新生成。
    """
    items = {item["id"]: item for item in batch}
    todo = list(batch)            # 还没有 node_id 的
    ready: dict[str, str] = {}    # id → node_id：服务端已生成，本地还没落盘
    done: set[str] = set()

    for attempt in range(1, RETRIES + 1):
        if not todo and not ready:
            break
        if todo:
            generated, failed, reason, unmatched = request_batch(todo)
            if reason:
                log(f"  第 {attempt} 次未成功：{reason}")
            if unmatched:
                log(f"    既没成功也没失败，不再重发：{unmatched}")
            ready.update(generated)
            todo = [item for item in todo if item["id"] in failed]
        for item_id, node_id in list(ready.items()):
            item = items[item_id]
            raw = RAW / (item_id + ".jpg")
            try:
                download(node_id, raw)
                to_webp(raw, ASSETS / item["thumb"])
                log(f"    完成 {item_id}（node_id {node_id}）")
                done.add(item_id)
                del ready[item_id]
            except Exception as error:
                log(f"    下载/转码失败 {item_id}（node_id {node_id}）: {error}")
        if (todo or ready) and attempt < RETRIES:
            time.sleep(GAP_S)

    return [item for item in batch if item["id"] not in done]


def main() -> int:
    dry = "--dry" in sys.argv
    RAW.mkdir(parents=True, exist_ok=True)
    catalog = json.loads(CATALOG.read_text(encoding="utf-8"))
    todo = [item for item in catalog["items"] if item.get("sp")]
    total = len(todo)
    pending = [item for item in todo if not (ASSETS / item["thumb"]).exists()]
    log(f"共 {total} 条样张，待生成 {len(pending)} 条")
    if dry:
        for item in pending:
            print(item["id"], item["sp"][:80])
        return 0

    failed: list[dict] = []
    for start in range(0, len(pending), BATCH):
        batch = pending[start:start + BATCH]
        log(f"批次 {start // BATCH + 1}: {[item['id'] for item in batch]}")
        failed.extend(run_batch(batch))
        if start + BATCH < len(pending):
            time.sleep(GAP_S)

    log(f"结束，未完成 {len(failed)}：{[item['id'] for item in failed]}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
