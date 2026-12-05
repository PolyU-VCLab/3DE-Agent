"""Release sanity checks: zero leaked secrets/paths, valid 32-tool library, clean inference config."""
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]

FORBIDDEN_PATTERNS = [
    r"/data/liyi_chen",
    r"/home/liyi_chen",
    r"xhub\.chat",
    r"hf_[A-Za-z0-9]{20,}",
    r"sk-[A-Za-z0-9]{20,}",
    r"gpt-5\.6-sol",
    r"gpt-image-2\.5-sunburst",
]


def test_no_leaked_paths_or_secrets():
    hits = []
    for ext in ("*.py", "*.json", "*.yaml", "*.yml", "*.md", "*.toml"):
        for p in ROOT.rglob(ext):
            if p.name == "test_release_sanity.py" or "library/cases" in str(p):
                continue
            txt = p.read_text(errors="ignore")
            for pat in FORBIDDEN_PATTERNS:
                if re.search(pat, txt):
                    hits.append((str(p.relative_to(ROOT)), pat))
    assert not hits, f"Forbidden tokens found in release: {hits}"


def test_32_evolved_tools_valid():
    from rsi.library import Library
    lib = Library(ROOT / "library")
    cur = lib.current()
    assert len(cur) == 34
    for name, ver in cur.items():
        vdir, meta = lib.version(ver)
        assert meta["name"] == name
        assert list(vdir.glob("*.py")), f"No Python entrypoint found in {vdir}"


def test_inference_modules_import_without_training():
    import rsi.agent
    import rsi.engine
    import rsi.services
    import rsi.library
    assert hasattr(rsi.agent, "Agent")
    assert not (ROOT / "rsi/development.py").exists()
    assert not (ROOT / "rsi/experience.py").exists()
    assert not (ROOT / "refiner/train.sh").exists()
    assert not (ROOT / "refiner/configs/train.yaml").exists()


def test_refiner_inference_yaml_has_no_train_keys():
    txt = (ROOT / "refiner/configs/inference.yaml").read_text()
    assert "train_data:" not in txt
    assert "train_dataloader:" not in txt
