"""Software bill of materials (CycloneDX 1.5): Python packages, screen packages and model files.

Run it in the environment that runs the app: python3 scripts/sbom.py > sbom.json
"""

import json
import re
import sys
from importlib import metadata
from pathlib import Path

from packaging.requirements import Requirement

ROOT = Path(__file__).resolve().parent.parent
VERSION = re.search(r'MODEL_VERSION = "(.+?)"', (ROOT / "backend/src/api/server.py").read_text(encoding="utf-8"))[1]


def norm(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def python_packages():
    """What requirements.txt asks for, and what those packages need in turn on this system."""
    lines = [x.split("#")[0].strip() for x in (ROOT / "requirements.txt").read_text(encoding="utf-8").splitlines()]
    todo, seen = [Requirement(x) for x in lines if x], set()
    while todo:
        need = todo.pop()
        key = (norm(need.name), *sorted(need.extras))
        if key in seen:
            continue
        seen.add(key)
        try:
            dist = metadata.distribution(need.name)
        except metadata.PackageNotFoundError:
            sys.exit(f"{need.name} is not installed: run this in the environment that runs the app")
        for text in dist.requires or []:
            child = Requirement(text)
            if child.marker is None or any(child.marker.evaluate({"extra": e}) for e in need.extras or {""}):
                todo.append(child)
        meta = dist.metadata
        found = [x.split(" :: ")[-1] for x in meta.get_all("Classifier", []) if x.startswith("License ::")]
        text = meta.get("License-Expression") or ", ".join(found) or (meta.get("License") or "").strip().split("\n")[0][:80] or "not stated"
        yield norm(need.name), {"type": "library", "name": meta["Name"], "version": dist.version, "purl": f"pkg:pypi/{norm(need.name)}@{dist.version}", "licenses": [{"license": {"name": text}}]}


def screen_packages():
    """Packages that end up in the built screens. Build tools are left out."""
    lock = json.loads((ROOT / "frontend/package-lock.json").read_text(encoding="utf-8"))
    for path, x in lock["packages"].items():
        if path and not x.get("dev") and not x.get("optional"):
            name = path.split("node_modules/")[-1]
            yield {"type": "library", "name": name, "version": x["version"], "purl": f"pkg:npm/{name.replace('@', '%40')}@{x['version']}", "licenses": [{"license": {"name": x.get("license", "not stated")}}]}


def models():
    for line in (ROOT / "scripts/models.sha256").read_text(encoding="utf-8").splitlines():
        digest, name = line.split()
        if name.endswith(".onnx"):
            yield {"type": "machine-learning-model", "name": Path(name).name, "version": VERSION, "hashes": [{"alg": "SHA-256", "content": digest}]}


parts = [*dict(sorted(python_packages())).values(), *screen_packages(), *models()]
json.dump(
    {"bomFormat": "CycloneDX", "specVersion": "1.5", "version": 1, "metadata": {"component": {"type": "application", "name": "SmartLiva", "version": VERSION}}, "components": parts},
    sys.stdout, ensure_ascii=False, indent=1,
)
