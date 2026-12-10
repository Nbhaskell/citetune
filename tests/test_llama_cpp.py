import io
import zipfile
from pathlib import Path

from tools.llama_cpp import extract


def _zip(files: dict[str, str]) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        for name, text in files.items():
            archive.writestr(name, text)
    return buffer.getvalue()


def test_extract_strips_the_top_folder(tmp_path: Path) -> None:
    data = _zip({"llama.cpp-b1/convert.py": "x", "llama.cpp-b1/gguf-py/a.py": "y", "other": "z"})
    extract(data, tmp_path, strip_prefix="llama.cpp-b1/")
    assert (tmp_path / "convert.py").read_text() == "x"
    assert (tmp_path / "gguf-py" / "a.py").read_text() == "y"
    assert not (tmp_path / "other").exists()


def test_extract_keeps_names_inside_the_target(tmp_path: Path) -> None:
    extract(_zip({"../escape.txt": "x"}), tmp_path / "t")
    assert not (tmp_path / "escape.txt").exists()
