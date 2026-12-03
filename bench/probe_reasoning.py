"""Точечный замер режимов мышления на одном запросе.

Отдельный скрипт, потому что каждый режим требует перезапуска llama-server, а
разворачивать ради этого полный этап бенчмарка дорого.
"""

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import requests  # noqa: E402

from bench.cases import INVOICE_FIELDS, score_fields  # noqa: E402
from vision_agent.config import get_config  # noqa: E402
from vision_agent.llm_client import prepare_image  # noqa: E402
from vision_agent.model_server import build_command  # noqa: E402
from vision_agent.prompts import build_prompts  # noqa: E402

IMAGE = PROJECT_ROOT / "bench" / "images" / "invoice.png"

MODES = [
    ("свободное мышление", []),
    ("effort=low", ["--reasoning", "on", "--reasoning-effort", "low"]),
    ("effort=minimal", ["--reasoning", "on", "--reasoning-effort", "minimal"]),
    ("budget=512", ["--reasoning", "on", "--reasoning-budget", "512"]),
    ("мышление выключено", ["--reasoning", "off"]),
]


def kill_server() -> None:
    subprocess.run(["taskkill", "/F", "/IM", "llama-server.exe"], capture_output=True)
    for _ in range(30):
        try:
            requests.get("http://127.0.0.1:8081/health", timeout=1)
            time.sleep(1)
        except requests.RequestException:
            return
    time.sleep(2)


def start(extra: list[str]) -> float:
    from vision_agent.model_server import normalize_extra_args

    cfg = get_config()
    cfg["server_launch"]["extra_args"] = normalize_extra_args(
        list(cfg["server_launch"].get("extra_args", [])) + extra, cfg
    )
    log_dir = Path(cfg["state_dir"]) / "bench-logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    with open(log_dir / "probe.log", "w", encoding="utf-8", errors="replace") as log_file:
        subprocess.Popen(
            build_command(cfg),
            stdout=log_file,
            stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL,
            creationflags=getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0),
        )

    started = time.time()
    while time.time() - started < 300:
        try:
            if requests.get("http://127.0.0.1:8081/health", timeout=2).status_code == 200:
                return time.time() - started
        except requests.RequestException:
            pass
        time.sleep(1.5)
    raise RuntimeError("сервер не поднялся")


def ask(chunks: list[str], system: str, user: str) -> dict:
    body = {
        "messages": [
            {"role": "system", "content": system},
            {
                "role": "user",
                "content": [{"type": "text", "text": user}]
                + [
                    {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{c}"}}
                    for c in chunks
                ],
            },
        ],
        "max_tokens": 4096,
        "temperature": 0.3,
        "stream": False,
    }
    started = time.time()
    response = requests.post(
        "http://127.0.0.1:8081/v1/chat/completions", json=body, timeout=900
    )
    data = response.json()
    choice = data["choices"][0]
    return {
        "sec": round(time.time() - started, 1),
        "finish": choice.get("finish_reason"),
        "usage": data["usage"],
        "thinking_chars": len(choice["message"].get("reasoning_content") or ""),
        "answer": choice["message"].get("content") or "",
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repeats", type=int, default=1)
    args = parser.parse_args()

    chunks, _ = prepare_image(str(IMAGE))
    system, user = build_prompts("ocr_image")

    print(f"{'режим':<22} {'время,с':>8} {'точн.':>6} {'finish':>8} "
          f"{'thinking':>9} {'ответ':>7} {'токенов':>8}")
    print("-" * 76)

    rows = []
    for label, extra in MODES:
        for run in range(args.repeats):
            kill_server()
            load_sec = start(extra)
            result = ask(chunks, system, user)
            scored = score_fields(result["answer"], INVOICE_FIELDS)

            rows.append({"mode": label, "load_sec": round(load_sec, 1), **result, "score": scored["score"]})
            print(
                f"{label:<22} {result['sec']:>8.1f} {scored['score']:>6.2f} "
                f"{str(result['finish']):>8} {result['thinking_chars']:>9} "
                f"{len(result['answer']):>7} {result['usage']['completion_tokens']:>8}"
            )
            if scored["score"] < 1.0:
                print(f"    не найдено: {[k for k, v in scored['detail'].items() if not v]}")

    out = PROJECT_ROOT / "bench" / "results" / "probe_reasoning.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nСохранено: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
