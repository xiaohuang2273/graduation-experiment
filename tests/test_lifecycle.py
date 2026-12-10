from pathlib import Path

from exp_sim.lifecycle import _weights_bytes


def test_weights_bytes_counts_nested_files(tmp_path: Path) -> None:
    (tmp_path / "a").write_bytes(b"123")
    (tmp_path / "nested").mkdir()
    (tmp_path / "nested" / "b").write_bytes(b"45")
    assert _weights_bytes(tmp_path) == 5
