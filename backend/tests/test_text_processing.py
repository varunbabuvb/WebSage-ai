from pathlib import Path

from app.agent.text_processing import prepare_chunks, process_webpage


def test_process_webpage_extracts_sample_html():
    sample_path = (
        Path(__file__).resolve().parents[1] / "evaluations" / "fixtures" / "books_product.html"
    )
    html = sample_path.read_text(encoding="utf-8")

    chunks, markdown_text = process_webpage(html)

    assert len(chunks) > 0
    assert "Victoria Woodhull" in markdown_text
    assert any("17.93" in chunk for chunk in chunks)


def test_process_webpage_strips_non_content_and_handles_empty():
    assert process_webpage("") == ([], "")
    assert process_webpage("   \n  ") == ([], "")

    html = """
    <html>
      <body>
        <nav>Skip Navigation</nav>
        <script>console.log("ignore");</script>
        <main><h1>WebSage AI</h1><p>Grounded answers with citations.</p></main>
        <footer>Footer text</footer>
      </body>
    </html>
    """
    chunks, markdown_text = process_webpage(html)
    assert "Skip Navigation" not in markdown_text
    assert "Footer text" not in markdown_text
    assert "console.log" not in markdown_text
    assert any("Grounded answers with citations." in chunk for chunk in chunks)


def test_prepare_chunks_handles_plain_text():
    text = "# Overview\n\nWebSage AI summarizes webpages.\n\nIt answers follow-up questions."
    chunks, cleaned = prepare_chunks(text)

    assert len(chunks) >= 1
    assert "Overview" in chunks[0]
    assert "WebSage AI summarizes webpages." in cleaned


def test_long_section_keeps_heading_on_every_subchunk_without_orphan_heading():
    long_p1 = "First paragraph about early career. " * 25
    long_p2 = "Second paragraph about emergency activism. " * 25
    html = f"""
    <html>
      <body>
        <main>
          <h2>Early political career</h2>
          <p>{long_p1}<sup class="reference"><a href="#ref1">[1]</a></sup></p>
          <p>{long_p2}</p>
          <div class="navbox">Ignore navigation box</div>
        </main>
      </body>
    </html>
    """
    chunks, markdown_text = process_webpage(html, chunk_size=500, chunk_overlap=50)

    assert len(chunks) >= 2
    assert all(chunk.startswith("Early political career\n\n") for chunk in chunks)
    assert all(chunk.strip() != "Early political career" for chunk in chunks)
    assert "Ignore navigation box" not in markdown_text
    assert "[1]" not in markdown_text

