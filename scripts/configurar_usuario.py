"""Troca o marcador SEU_USUARIO pelo usuário (ou organização) do GitHub dono do repositório.

Atualiza os botões "Abrir no Colab" do README e dos notebooks e a célula de
configuração que clona o repositório no Colab. Rode uma vez, na raiz:

    python scripts/configurar_usuario.py seu-usuario

Funciona no Windows, Linux e macOS e preserva os fins de linha dos arquivos.
"""

import sys
from pathlib import Path

MARCADOR = "SEU_USUARIO"
RAIZ = Path(__file__).resolve().parent.parent


def main() -> None:
    if len(sys.argv) != 2 or sys.argv[1].startswith("-"):
        sys.exit(__doc__)
    usuario = sys.argv[1]
    arquivos = [RAIZ / "README.md", RAIZ / "CONTRIBUTING.md", *sorted((RAIZ / "notebooks").glob("*.ipynb"))]
    alterados = 0
    for arquivo in arquivos:
        texto = arquivo.read_bytes().decode("utf-8")
        if MARCADOR in texto:
            arquivo.write_bytes(texto.replace(MARCADOR, usuario).encode("utf-8"))
            print("atualizado:", arquivo.relative_to(RAIZ))
            alterados += 1
    print(f"{alterados} arquivo(s) atualizado(s)." if alterados else "Nada a trocar: o marcador já foi substituído.")


if __name__ == "__main__":
    main()
