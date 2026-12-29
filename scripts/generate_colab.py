"""Generate the NEREL Colab notebook and its navigation page."""

import json
import subprocess
import tomllib
from pathlib import Path


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    original = root / "NEREL_MultiTask_Notebook.ipynb"
    output = root / "NEREL_MultiTask_Colab.ipynb"
    notebook = json.loads(original.read_text(encoding="utf-8"))
    project = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))[
        "project"
    ]
    requirements = project["dependencies"]
    repository = subprocess.check_output(
        ["git", "remote", "get-url", "origin"], cwd=root, text=True
    ).strip()
    revision = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=root, text=True
    ).strip()

    introduction = [
        "# NEREL в Google Colab\n",
        "\n",
        (
            "Выполните ячейку настройки, затем запускайте остальные ячейки по порядку. "
            "Настройка загружает модули из репозитория и устанавливает пакеты в ядро Colab. "
            "Для загрузки датасета и модели нужен интернет.\n"
        ),
        "\n",
        f"**Python:** `{project['requires-python']}`\n",
        "\n",
        "## Зависимости проекта\n",
        "\n",
        "Прямые зависимости из `pyproject.toml`:\n",
        "\n",
        *[f"- `{requirement}`\n" for requirement in requirements],
    ]
    repository_setup = f"""import os
import subprocess
import sys
import tempfile
from pathlib import Path

checkout = Path(tempfile.mkdtemp(prefix="nerel-colab-"))
subprocess.run(
    ["git", "clone", "--quiet", "--no-checkout", {repository!r}, str(checkout)],
    check=True,
)
subprocess.run(
    ["git", "checkout", "--quiet", "--detach", {revision!r}],
    cwd=checkout,
    check=True,
)

requirements = {requirements!r}
subprocess.run([sys.executable, "-m", "pip", "install", *requirements], check=True)

os.chdir(checkout)
sys.path.insert(0, str(checkout))
"""
    for cell in notebook["cells"]:
        if cell["cell_type"] == "code":
            cell["execution_count"] = None
            cell["outputs"] = []

    notebook["cells"][:0] = [
        {
            "id": "colab-introduction",
            "cell_type": "markdown",
            "metadata": {},
            "source": introduction,
        },
        {
            "id": "colab-setup",
            "cell_type": "code",
            "metadata": {},
            "execution_count": None,
            "outputs": [],
            "source": repository_setup.splitlines(keepends=True),
        },
    ]
    notebook["metadata"]["kernelspec"]["display_name"] = "Python 3"
    notebook["metadata"]["language_info"].pop("version", None)
    output.write_text(
        json.dumps(notebook, ensure_ascii=False, indent=1) + "\n", encoding="utf-8"
    )

    published_notebook = (
        "https://colab.research.google.com/github/"
        f"Dmitri00/NLP_NERel_project/blob/main/{output.name}"
    )
    (root / "notebooks_navigation.md").write_text(
        "# Ноутбуки\n\n"
        "## NEREL MultiTask\n\n"
        "[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)]"
        f"({published_notebook})\n\n"
        "После открытия выполните первую кодовую ячейку, чтобы загрузить модули "
        "проекта и установить зависимости.\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
