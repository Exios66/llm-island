import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location("render_log", ROOT / "scripts" / "render_log.py")
render = importlib.util.module_from_spec(spec)
spec.loader.exec_module(render)
ansi = render.ansi_to_html


def test_escaping():
    assert ansi("<b>&\"x\"</b>") == "&lt;b&gt;&amp;&quot;x&quot;&lt;/b&gt;"


def test_basic_colour_bold_and_reset():
    out = ansi("\x1b[1m\x1b[32mgreen\x1b[0m plain")
    assert 'class="b"' in out and "color:#3fb950;" in out
    assert out.endswith("</span> plain")
    assert out.count("<span") == out.count("</span>")


def test_background_and_bright():
    out = ansi("\x1b[91;44mx\x1b[0m")
    assert "color:#ffa198;" in out and "background:#58a6ff;" in out


def test_256_colour():
    assert "color:#ff0000;" in ansi("\x1b[38;5;196mx")  # cube
    assert "color:#ff7b72;" in ansi("\x1b[38;5;1mx")  # basic palette
    assert "color:#080808;" in ansi("\x1b[38;5;232mx")  # grey ramp
    assert "background:#0000ff;" in ansi("\x1b[48;5;21mx")
    assert "5" not in ansi("\x1b[38;5;196mx").replace("#ff0000", "").split(">")[1].split("<")[0]


def test_truecolor_and_following_codes():
    out = ansi("\x1b[38;2;10;20;30;1mx\x1b[0m")
    assert "color:#0a141e;" in out and 'class="b"' in out
    out = ansi("\x1b[48;2;255;0;128mx")
    assert "background:#ff0080;" in out and "color:" not in out


def test_colour_carries_across_lines_and_closes_spans():
    out = ansi("\x1b[31mone\ntwo\x1b[0m\nthree")
    lines = out.split("\n")
    assert all(l.count("<span") == l.count("</span>") for l in lines)
    assert "color:#ff7b72;" in lines[1] and "<span" not in lines[2]


def test_malformed_extended_colour_is_ignored():
    assert ansi("\x1b[38;5mx") == "x"
    assert ansi("\x1b[38;2;1;2mx") == "x"


def test_file_uri_for_paths_with_spaces(tmp_path):
    d = tmp_path / "dir with #hash"
    d.mkdir()
    uri = (d / "out.html").as_uri()
    assert " " not in uri and "%23" in uri
