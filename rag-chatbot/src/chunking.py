def chunk_markdown_sections(docs, max_chars: int = 600):
    chunks = []
    for doc in docs:
        sections = doc["text"].split("\n## ")
        for i, sec in enumerate(sections):
            if i == 0:
                # Пропускаємо загальний заголовок документа, щоб не засмічував топ-1
                continue
            text = "## " + sec.strip()
            for start in range(0, len(text), max_chars):
                part = text[start:start + max_chars].strip()
                if part:
                    chunks.append({
                        "id": f"{doc['source']}::{len(chunks)}",
                        "source": doc["source"],
                        "text": part,
                    })
    return chunks
