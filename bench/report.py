"""Сводка по результатам бенчмарка."""

import json
from collections import defaultdict
from pathlib import Path


def load(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _fmt(value: float, digits: int = 2) -> str:
    return f"{value:.{digits}f}"


def render(measurements: list[dict], title: str = "") -> str:
    """Сгруппировать по варианту и случаю: точность, время, токены."""
    if not measurements:
        return "Нет результатов."

    groups: dict[str, list[dict]] = defaultdict(list)
    for m in measurements:
        groups[(m["variant"], m["case"])].append(m)

    lines = []
    if title:
        lines.append(f"### {title}\n")

    header = (
        f"{'вариант':<20} {'случай':<20} {'точн.':>6} {'время,с':>9} "
        f"{'prompt':>7} {'ген':>6} {'gen t/s':>8} {'VRAM':>6} {'загрузка':>9} {'ошибки':>7}"
    )
    lines.append(header)
    lines.append("-" * len(header))

    by_variant: dict[str, list[dict]] = defaultdict(list)
    for (variant, case), rows in groups.items():
        by_variant[variant].extend(rows)

    for variant in by_variant:
        for case in sorted({c for v, c in groups if v == variant}):
            rows = groups[(variant, case)]
            score = sum(r["score"] for r in rows) / len(rows)
            wall = sum(r["wall_sec"] for r in rows) / len(rows)
            prompt_toks = sum(r["prompt_tokens"] for r in rows) / len(rows)
            gen_toks = sum(r["completion_tokens"] for r in rows) / len(rows)
            gen_tps = [r["gen_tps"] for r in rows if r["gen_tps"] > 0]
            tps = sum(gen_tps) / len(gen_tps) if gen_tps else 0.0
            vram = max((r["vram_mb"] for r in rows), default=0)
            load = max((r["load_sec"] for r in rows), default=0)
            errors = sum(1 for r in rows if r["error"])

            lines.append(
                f"{variant:<20} {case:<20} {score:>6.2f} {wall:>9.1f} "
                f"{prompt_toks:>7.0f} {gen_toks:>6.0f} {tps:>8.1f} "
                f"{(str(vram) if vram else '-'):>6} {(str(load) if load else '-'):>9} "
                f"{(str(errors) if errors else '-'):>7}"
            )
        lines.append("")

    # Итог по варианту
    lines.append("Итог по варианту (среднее по всем случаям):")
    summary_header = f"{'вариант':<20} {'точн.':>6} {'время,с':>9} {'prompt':>7} {'ген':>6} {'VRAM':>6}"
    lines.append(summary_header)
    lines.append("-" * len(summary_header))
    for variant in by_variant:
        rows = by_variant[variant]
        score = sum(r["score"] for r in rows) / len(rows)
        wall = sum(r["wall_sec"] for r in rows) / len(rows)
        prompt_toks = sum(r["prompt_tokens"] for r in rows) / len(rows)
        gen_toks = sum(r["completion_tokens"] for r in rows) / len(rows)
        vram = max((r["vram_mb"] for r in rows), default=0)
        lines.append(
            f"{variant:<20} {score:>6.2f} {wall:>9.1f} {prompt_toks:>7.0f} "
            f"{gen_toks:>6.0f} {(str(vram) if vram else '-'):>6}"
        )

    errors = [f"{r['variant']}/{r['case']}: {r['error']}" for r in measurements if r["error"]]
    if errors:
        lines.append("\nОшибки:")
        lines.extend(f"  {e}" for e in errors)

    return "\n".join(lines)


def render_file(path: Path, title: str = "") -> str:
    return render(load(path), title or path.stem)


def main() -> int:
    import sys

    if len(sys.argv) < 2:
        print("Использование: python -X utf8 bench\\report.py <results.jsonl> [...]")
        return 1
    for arg in sys.argv[1:]:
        path = Path(arg)
        print(render_file(path))
        print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
