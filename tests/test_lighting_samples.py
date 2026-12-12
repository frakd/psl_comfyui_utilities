# -*- coding: utf-8 -*-
"""Unit tests for tools/gen_lighting_samples.py —— 不发真实请求，全部用假响应。

守住一条底线：每个 id 只向服务端请求到拿到 node_id 为止，下载失败只重下、不重新生成；
既没成功也没失败的条目绝不重发（重发会白烧额度）。
"""

import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
MODULE_PATH = REPO_ROOT / "tools" / "gen_lighting_samples.py"
spec = importlib.util.spec_from_file_location("psl_lighting_samples", MODULE_PATH)
module = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = module
spec.loader.exec_module(module)


def _items(*ids):
    return [{"id": i, "sp": "prompt " + i, "thumb": f"lens/{i}.webp"} for i in ids]


@pytest.fixture()
def gen(tmp_path, monkeypatch):
    raw = tmp_path / "raw"
    assets = tmp_path / "assets"
    raw.mkdir()
    assets.mkdir()
    monkeypatch.setattr(module, "RAW", raw)
    monkeypatch.setattr(module, "ASSETS", assets)
    monkeypatch.setattr(module, "GAP_S", 0)
    monkeypatch.setattr(module, "to_webp", lambda src, dest: None)

    calls = []
    downloads = []
    responses = []
    flaky = {}

    def fake_run_json(args, timeout=900):
        payload = json.loads((raw / "args.json").read_text(encoding="utf-8"))
        calls.append([r["output_file"] for r in payload["requests"]])
        if not responses:
            raise AssertionError("unexpected extra request")
        item = responses.pop(0)
        if isinstance(item, Exception):
            raise item
        return item

    def fake_download(node_id, dest):
        downloads.append(node_id)
        if flaky.get(node_id):
            flaky[node_id] -= 1
            raise RuntimeError("network hiccup")
        dest.write_bytes(b"x")

    monkeypatch.setattr(module, "run_json", fake_run_json)
    monkeypatch.setattr(module, "download", fake_download)
    return SimpleNamespace(calls=calls, downloads=downloads, responses=responses, flaky=flaky)


def test_suffixed_names_and_download_retry(gen):
    """资产库给重名文件加的 " (N)" 序号要能对上；下载失败只重下，不重新生成。"""
    gen.responses.extend([
        {
            "summary": "Batch processing completed: 2/3 succeeded",
            "success_items": [
                {"node_id": "n1", "file_name": "a.jpg"},
                {"node_id": "n2", "file_name": "b (3).jpg"},
            ],
            "failed_items": [{"index": 2, "error_msg": "429", "err_code": 429}],
        },
        {
            "summary": "Batch processing completed: 1/1 succeeded",
            "success_items": [{"node_id": "n3", "file_name": "c (1).jpg"}],
            "failed_items": [],
        },
    ])
    gen.flaky["n2"] = 1

    left = module.run_batch(_items("a", "b", "c"))

    assert [item["id"] for item in left] == []
    assert gen.calls == [["a.jpg", "b.jpg", "c.jpg"], ["c.jpg"]]
    assert gen.downloads == ["n1", "n2", "n2", "n3"]


def test_unknown_items_are_not_requested_again(gen):
    """既没成功也没失败的条目只发一次，绝不重发。"""
    gen.responses.append({
        "summary": "Batch processing completed: 1/1 succeeded",
        "success_items": [{"node_id": "n9", "file_name": "zzz.jpg"}],
        "failed_items": [],
    })

    left = module.run_batch(_items("d"))

    assert [item["id"] for item in left] == ["d"]
    assert gen.calls == [["d.jpg"]]
    assert gen.downloads == []


def test_tool_level_error_is_retried(gen):
    """整个调用被拒（工具级限流）时一条都没生成，可以重发。"""
    gen.responses.extend([
        RuntimeError("rate limit exceeded"),
        {
            "summary": "Batch processing completed: 1/1 succeeded",
            "success_items": [{"node_id": "n5", "file_name": "e.jpg"}],
            "failed_items": [],
        },
    ])

    left = module.run_batch(_items("e"))

    assert [item["id"] for item in left] == []
    assert gen.calls == [["e.jpg"], ["e.jpg"]]
