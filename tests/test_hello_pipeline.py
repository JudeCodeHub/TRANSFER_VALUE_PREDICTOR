from pathlib import Path

from tvp.hello_pipeline import read_shape


def test_read_shape(tmp_path: Path) -> None:
    csv_path = tmp_path / "sample.csv"
    csv_path.write_text("name,value\nA,10\nB,20\n", encoding="utf-8")
    assert read_shape(csv_path) == (2, 2)
