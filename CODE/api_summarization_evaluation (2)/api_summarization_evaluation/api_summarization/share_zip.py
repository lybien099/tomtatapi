"""Tạo ZIP để gửi: chỉ đóng gói mã ứng dụng và .env trống từ mẫu."""
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

ROOT = Path(__file__).resolve().parent
SHARE_FILES = (
    "start_web.cmd", "bootstrap.py", "web_app.py", "api_summarizer.py", "env_config.py",
    "requirements_web.txt", ".env.example", ".gitignore", "README_summarize_api.md",
    "HUONG_DAN_CHAY.txt", "data_sample.json", "prompts_sample.json", "prompts_d50_d100.json",
    "web/index.html", "web/style.css", "web/app.js", "share_zip.py",
)


def build_zip(destination=None):
    destination = Path(destination or ROOT.parent / "api_summarization_share.zip")
    for name in SHARE_FILES:
        if not (ROOT / name).is_file():
            raise FileNotFoundError(f"Thieu file ung dung: {name}")
    prefix = "api_summarization/"
    temporary = destination.with_suffix(".zip.tmp")
    with ZipFile(temporary, "w", compression=ZIP_DEFLATED) as archive:
        for name in SHARE_FILES:
            archive.write(ROOT / name, prefix + name)
        archive.writestr(prefix + ".env", (ROOT / ".env.example").read_bytes())
    temporary.replace(destination)
    return destination


if __name__ == "__main__":
    print(build_zip())
