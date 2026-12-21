r"""백엔드 `app/` 코드를 수정하지 않고 브라우저에서 `/api/v1` + `/voice` + `/tts`를 통합 테스트하는 독립 실행기.

실행 방법:
    uv run uvicorn tests.voice_demo.server:app --host 127.0.0.1 --port 8000
    (Windows PowerShell 예시: .\.venv\Scripts\python.exe -m uvicorn tests.voice_demo.server:app --host 127.0.0.1 --port 8000)

브라우저 접속:
    http://127.0.0.1:8000/
"""
from __future__ import annotations

from pathlib import Path

from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from app.main import create_app

DEMO_DIR = Path(__file__).resolve().parent

app = create_app(serve_static=False)
app.mount('/demo-static', StaticFiles(directory=DEMO_DIR), name='demo-static')


@app.get('/', include_in_schema=False)
def demo_index() -> FileResponse:
    return FileResponse(DEMO_DIR / 'index.html')


def main() -> None:
    import uvicorn

    uvicorn.run(app, host='127.0.0.1', port=8000, access_log=False)


if __name__ == '__main__':
    main()
