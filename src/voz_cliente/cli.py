import argparse
import json
from pathlib import Path

from voz_cliente import caminhos


def _baixar(args: argparse.Namespace) -> None:
    from voz_cliente.base.baixar import baixar

    baixar(caminhos.FONTES, caminhos.BRUTO, args.pacote)
    print(f"Base conferida em {caminhos.BRUTO}")


def _preparar(_: argparse.Namespace) -> None:
    from voz_cliente.base.preparar import preparar

    avaliacoes, documentos, relatorio = preparar(caminhos.BRUTO)
    avaliacoes.drop(columns="texto").to_parquet(caminhos.AVALIACOES, index=False)
    documentos.to_parquet(caminhos.DOCUMENTOS, index=False)
    caminhos.RELATORIO_BASE.parent.mkdir(exist_ok=True)
    texto = json.dumps(relatorio, ensure_ascii=False, indent=2)
    caminhos.RELATORIO_BASE.write_text(texto + "\n", encoding="utf-8")
    print(texto)


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="voz", description="Voz do cliente nas avaliações da Olist"
    )
    comandos = parser.add_subparsers(required=True)
    baixar = comandos.add_parser("baixar", help="baixa a base e confere os arquivos")
    baixar.add_argument("--pacote", type=Path, help="usa um zip já baixado do Kaggle")
    baixar.set_defaults(func=_baixar)
    preparar = comandos.add_parser("preparar", help="gera os documentos a partir da base")
    preparar.set_defaults(func=_preparar)
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
