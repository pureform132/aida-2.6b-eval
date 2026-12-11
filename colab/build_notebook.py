#!/usr/bin/env python3
"""Construye AIDA_LFM_Finetune_Colab.ipynb a partir de las piezas del directorio build.

Entradas (las producen otros agentes en paralelo):
  cells_train.py      CELLS = [(kind, text), ...]  entrenamiento + configuración
  cells_eval_save.py  CELLS = [(kind, text), ...]  evaluación, guardado y cierre
  app_gradio.py       módulo completo con build_app() y launch()

Salida:
  ../AIDA_LFM_Finetune_Colab.ipynb (un nivel arriba de build/)

Uso:
  python build_notebook.py
  python build_notebook.py --build-dir tmp --out tmp/prueba.ipynb
"""

from __future__ import annotations

import argparse
import base64
import importlib
import json
import sys
from pathlib import Path
from typing import NoReturn

NOTEBOOK_NAME = "AIDA_LFM_Finetune_Colab.ipynb"
REQUIRED_PIECES = ("cells_train.py", "cells_eval_save.py", "app_gradio.py")

BUILD_DIR = Path(__file__).resolve().parent

KIND_ALIASES = {
    "md": "markdown",
    "markdown": "markdown",
    "code": "code",
    "py": "code",
    "python": "code",
}


def fail(message: str) -> NoReturn:
    print(f"ERROR: {message}", file=sys.stderr)
    sys.exit(1)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Construye el notebook de fine-tuning de AIDA.")
    parser.add_argument(
        "--build-dir",
        type=Path,
        default=BUILD_DIR,
        help="directorio con las piezas (por defecto, el de este script)",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=BUILD_DIR.parent / NOTEBOOK_NAME,
        help="ruta del .ipynb de salida",
    )
    return parser.parse_args()


def normalize_newlines(text: str) -> str:
    return text.replace("\r\n", "\n").replace("\r", "\n")


def check_pieces(build_dir: Path) -> None:
    missing = [name for name in REQUIRED_PIECES if not (build_dir / name).is_file()]
    if missing:
        fail(
            f"faltan piezas en {build_dir}: {', '.join(missing)}. "
            "Las producen otros agentes en paralelo; espera a que existan "
            "o prueba con stubs en un subdirectorio temporal."
        )


def load_module_cells(build_dir: Path, module_name: str) -> list[tuple[str, str]]:
    if str(build_dir) not in sys.path:
        sys.path.insert(0, str(build_dir))
    try:
        module = importlib.import_module(module_name)
    except Exception as exc:
        fail(f"no se pudo importar {module_name}.py: {exc!r}")
    raw = getattr(module, "CELLS", None)
    if raw is None:
        fail(f"{module_name}.py no define CELLS = [(kind, text), ...]")
    if not isinstance(raw, (list, tuple)):
        fail(f"{module_name}.CELLS debe ser una lista de tuplas (kind, text)")
    cells: list[tuple[str, str]] = []
    for index, item in enumerate(raw):
        if not isinstance(item, (list, tuple)) or len(item) != 2:
            fail(f"{module_name}.CELLS[{index}] no es una tupla (kind, text)")
        kind_raw, text = item
        kind = KIND_ALIASES.get(str(kind_raw).strip().lower())
        if kind is None:
            fail(
                f"{module_name}.CELLS[{index}] tiene tipo desconocido "
                f"{kind_raw!r} (usa 'md' o 'code')"
            )
        if not isinstance(text, str):
            fail(f"{module_name}.CELLS[{index}] no contiene texto")
        cells.append((kind, normalize_newlines(text)))
    return cells


def wrap_b64(data: str, width: int = 96) -> str:
    chunks = [data[i : i + width] for i in range(0, len(data), width)]
    return "\n".join(f'    "{chunk}"' for chunk in chunks)


def interfaz_cells(app_source: str) -> list[tuple[str, str]]:
    encoded = base64.b64encode(app_source.encode("utf-8")).decode("ascii")
    markdown = (
        "## Interfaz\n"
        "\n"
        "Esta celda escribe `/content/app_gradio.py` y lanza la interfaz Gradio "
        "para chatear con el modelo recién afinado.\n"
    )
    code = (
        "# Escribe app_gradio.py en /content y lanza la interfaz Gradio\n"
        "import base64\n"
        "import importlib\n"
        "import sys\n"
        "\n"
        "APP_GRADIO_B64 = (\n"
        f"{wrap_b64(encoded)}\n"
        ")\n"
        "\n"
        'with open("/content/app_gradio.py", "w", encoding="utf-8") as f:\n'
        '    f.write(base64.b64decode(APP_GRADIO_B64).decode("utf-8"))\n'
        "\n"
        "# Recarga el módulo si ya estaba importado (al re-ejecutar la celda)\n"
        'if "app_gradio" in sys.modules:\n'
        '    importlib.reload(sys.modules["app_gradio"])\n'
        "\n"
        "from app_gradio import launch\n"
        "launch()\n"
    )
    return [("markdown", markdown), ("code", code)]


def make_cell(kind: str, text: str, index: int) -> dict:
    lines = text.splitlines(keepends=True) or [""]
    cell: dict = {
        "cell_type": kind,
        "id": f"cell-{index:03d}",
        "metadata": {},
        "source": lines,
    }
    if kind == "code":
        cell["execution_count"] = None
        cell["outputs"] = []
    return cell


def make_notebook(cells: list[tuple[str, str]]) -> dict:
    return {
        "cells": [
            make_cell(kind, text, index)
            for index, (kind, text) in enumerate(cells, start=1)
        ],
        "metadata": {
            "accelerator": "GPU",
            "colab": {
                "gpuType": "T4",
                "provenance": [],
                "toc_visible": True,
            },
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {"name": "python"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


def write_notebook(notebook: dict, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        import nbformat
    except ImportError:
        out_path.write_text(
            json.dumps(notebook, indent=1, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        return
    node = nbformat.reads(json.dumps(notebook), as_version=4)
    try:
        nbformat.validate(node)
    except Exception as exc:  # nbformat.ValidationError
        fail(f"el notebook generado no pasa la validación de nbformat: {exc}")
    nbformat.write(node, str(out_path))


def main() -> None:
    args = parse_args()
    build_dir = args.build_dir.resolve()
    out_path = args.out.resolve()

    check_pieces(build_dir)

    train_cells = load_module_cells(build_dir, "cells_train")
    eval_cells = load_module_cells(build_dir, "cells_eval_save")
    app_source = normalize_newlines(
        (build_dir / "app_gradio.py").read_text(encoding="utf-8")
    )

    cells = train_cells + interfaz_cells(app_source) + eval_cells
    if not cells:
        fail("no hay celdas que escribir: CELLS está vacío en las piezas de entrada")

    write_notebook(make_notebook(cells), out_path)
    print(f"NOTEBOOK_OK {out_path} {len(cells)}")


if __name__ == "__main__":
    main()
