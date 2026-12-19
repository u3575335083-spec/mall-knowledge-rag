"""Create a local development configuration, without overwriting any .env."""
from pathlib import Path
from secrets import token_hex


def main():
    root = Path(__file__).resolve().parents[1]
    text = (root / ".env.example").read_text(encoding="utf-8")
    text = text.replace("REPLACE_NEO4J", token_hex(20)).replace("REPLACE_MINIO", token_hex(20))
    try:
        with (root / ".env").open("x", encoding="utf-8") as stream:
            stream.write(text)
    except FileExistsError:
        raise SystemExit(".env 已存在，为保护你的配置没有写入。")
    print("已在仓库根目录创建 .env。请保留本地凭据，勿提交或分享。")


if __name__ == "__main__":
    main()
