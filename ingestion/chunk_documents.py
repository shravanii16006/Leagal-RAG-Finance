"""
Phase 2 - Step 2: Chunker
Splits processed text files into overlapping chunks ready for embedding.
"""

import json
from pathlib import Path


# ── Config ────────────────────────────────────────────────────────────────────
PROCESSED_DIR = Path("data/processed")
CHUNKS_DIR = Path("data/chunks")
CHUNKS_DIR.mkdir(parents=True, exist_ok=True)

CHUNK_SIZE = 300        # words per chunk
CHUNK_OVERLAP = 50      # overlapping words between chunks


def split_into_chunks(text: str, chunk_size: int, overlap: int) -> list[str]:
    """Split text into overlapping word-based chunks."""
    words = text.split()
    chunks = []
    start = 0

    while start < len(words):
        end = start + chunk_size
        chunk = " ".join(words[start:end])
        chunks.append(chunk)

        # Move forward by (chunk_size - overlap)
        start += chunk_size - overlap

        # Stop if remaining words are too few to be useful
        if start < len(words) and len(words) - start < 30:
            # Add the last small piece to the last chunk instead
            break

    return chunks


def chunk_all_documents():
    """Read parse summary, chunk each processed file, save chunks with metadata."""

    summary_path = PROCESSED_DIR / "parse_summary.json"

    if not summary_path.exists():
        print("❌ parse_summary.json not found — run parse_pdfs.py first")
        return

    with open(summary_path, "r", encoding="utf-8") as f:
        parsed_files = json.load(f)

    all_chunks = []
    chunk_id = 0

    for file_info in parsed_files:
        processed_file = PROCESSED_DIR / file_info["processed_file"]

        if not processed_file.exists():
            print(f"⚠️  File not found: {processed_file} — skipping")
            continue

        print(f"✂️  Chunking: {file_info['filename']}")

        text = processed_file.read_text(encoding="utf-8")
        chunks = split_into_chunks(text, CHUNK_SIZE, CHUNK_OVERLAP)

        for i, chunk_text in enumerate(chunks):
            chunk = {
                "chunk_id": f"chunk_{chunk_id:05d}",
                "text": chunk_text,
                "source": file_info["source"],
                "source_folder": file_info["source_folder"],
                "original_file": file_info["filename"],
                "chunk_index": i,
                "total_chunks": len(chunks),
                "word_count": len(chunk_text.split()),
            }
            all_chunks.append(chunk)
            chunk_id += 1

        print(f"   ✅ {len(chunks)} chunks created")

    # Save all chunks to a single JSON file
    chunks_path = CHUNKS_DIR / "all_chunks.json"
    with open(chunks_path, "w", encoding="utf-8") as f:
        json.dump(all_chunks, f, indent=2, ensure_ascii=False)

    # Print summary
    print(f"\n{'='*50}")
    print(f"✅ Chunking complete")
    print(f"📦 Total chunks: {len(all_chunks)}")
    print(f"📁 Saved to: {chunks_path}")

    # Breakdown by source
    print("\n📊 Chunks by source:")
    source_counts = {}
    for chunk in all_chunks:
        src = chunk["source"]
        source_counts[src] = source_counts.get(src, 0) + 1

    for src, count in source_counts.items():
        print(f"   {src}: {count} chunks")

    return all_chunks


if __name__ == "__main__":
    chunk_all_documents()
