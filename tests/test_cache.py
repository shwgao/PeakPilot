"""A cache hit needs the same inputs and an unmodified, completed output set."""
import os
from pathlib import Path

from peaktriage.cache import StepCache
from peaktriage.contract import load_model_module


def test_measurement_needs_matching_source_config_and_outputs(tmp_path, monkeypatch):
    model = tmp_path / "model.py"
    model.write_text("version = 1")
    timed, trace = tmp_path / "timing.json", tmp_path / "profile.json"

    def cache(batch=4):
        args = ["python", "-m", "peaktriage.profile.lifetime", "--model", str(model),
                "--batch-size", str(batch), "--measure-out", str(timed), "--out", str(trace)]
        return StepCache(args, trace, os.environ)

    trace.write_text("{}")
    assert not cache().finish()
    timed.write_text("{")
    assert not cache().finish()
    timed.write_text('{"peak_mib": 123}')
    assert cache().finish()
    assert cache().valid()
    assert not cache(7).valid()
    model.write_text("version = 2")
    assert not cache().valid()
    model.write_text("version = 1")
    with monkeypatch.context() as mp:
        mp.setenv("PT_AMP_VALIDATE", "another precision")
        assert not cache().valid()
    trace.write_text('{"trace": "replaced"}')
    assert not cache().valid()
    trace.write_text("{}")
    timed.unlink()
    assert not cache().valid()
    cache().reset()
    assert not trace.exists() and not cache().stamp.exists()


def test_same_size_replacement_after_import(tmp_path):
    import py_compile
    model = Path(tmp_path, "generated.py")
    model.write_text("def get_model(): return 1\ndef get_inputs(n): return n\n")
    py_compile.compile(str(model), doraise=True)
    stamp = model.stat().st_mtime_ns
    assert load_model_module(model).get_model() == 1
    model.write_text(model.read_text().replace("return 1", "return 2"))
    os.utime(model, ns=(stamp, stamp))
    assert load_model_module(model).get_model() == 2
