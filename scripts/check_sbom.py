"""Проверка состава образа и выделение зависимостей, которые нужно согласовать."""
import json
import sys
from pathlib import Path

sbom = json.loads(Path(sys.argv[1]).read_text())
packages = sbom.get('packages', [])
if not packages:
    raise SystemExit('SBOM has no packages')
allowed = {'fastapi', 'uvicorn', 'grpcio', 'onnx', 'safetensors'}
python_packages = sorted({p['name'] for p in packages if any(
    str(ref.get('referenceLocator','')).startswith('pkg:pypi/')
    for ref in p.get('externalRefs', []))})
if not {'fastapi', 'uvicorn', 'onnx', 'numpy', 'pydantic'} <= set(python_packages):
    raise SystemExit('SBOM lacks expected Python dependencies')
print(json.dumps({'packages':len(packages),'python_packages':python_packages,
                  'require_instructor_approval':sorted(set(python_packages)-allowed)}, indent=2))
