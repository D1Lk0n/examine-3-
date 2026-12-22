def generate_answer(query: str, contexts: list[dict]) -> str:
    q = query.strip().lower()
    if q in {"привіт", "hi", "hello", "вітаю", "добрий день", "хай"}:
        return (
            "Привіт! Я гід по настільних іграх. "
            "Напиши складність (висока, середня, низька), кількість гравців або тему."
        )
    if not contexts:
        return "У базі знань не знайдено релевантних карток щодо запиту."

    lines = [f"За запитом «{query}» знайдено:\n"]
    for idx, ctx in enumerate(contexts, 1):
        raw_lines = [ln.strip() for ln in ctx["text"].splitlines() if ln.strip()]
        title = raw_lines[0].lstrip("# ").strip() if raw_lines else "Картка"
        details = " ".join(ln.lstrip("- ").strip() for ln in raw_lines[1:4])
        lines.append(f"{idx}. **{title}** — {details} *(джерело: {ctx['source']})*")
    return "\n".join(lines)
