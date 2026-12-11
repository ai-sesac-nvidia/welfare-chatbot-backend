# Chatbot

FastAPI 서버가 PostgreSQL에 연결하고, Ollama를 통해 로컬 채팅 모델을 사용합니다. 아래 명령은 모두 `pyproject.toml`이 있는 프로젝트 루트에서 실행합니다.

## 1. 실행 환경 준비

[uv](https://docs.astral.sh/uv/getting-started/installation/), PostgreSQL, Ollama가 필요합니다. 프로젝트의 Python 버전은 `.python-version`에 기록되어 있습니다.

```bash
uv sync --locked
```

이 명령은 `uv.lock`에 고정된 의존성을 프로젝트의 `.venv`에 설치합니다. 가상환경을 직접 활성화하지 않아도 `uv run`이 이 환경을 사용합니다.

## 2. 환경 변수 설정

프로젝트 루트에 `.env`가 없다면 예시 파일을 복사합니다. 이미 `.env`가 있다면 기존 파일을 편집합니다.

```bash
cp -n .env.example .env
```

아래 형식으로 실제 PostgreSQL 접속 정보와 Ollama 모델을 설정합니다. `DB_USER`와 `DB_PASSWORD`는 예시 자리표시자입니다.

```dotenv
DATABASE_URL=postgresql+psycopg://DB_USER:DB_PASSWORD@127.0.0.1:5432/welfare_chatbot
LLM_MODEL=qwen3.5:9b-q4_K_M
OLLAMA_BASE_URL=http://127.0.0.1:11434
```

| 변수 | 기본값 | 설정 방법 |
| --- | --- | --- |
| `DATABASE_URL` | 필수 | `postgresql+psycopg://` 형식으로 사용자, 비밀번호, 호스트, 포트, DB 이름을 지정합니다. DB 이름은 `welfare_chatbot`이어야 합니다. 비밀번호의 `@`, `#` 같은 URL 예약 문자는 퍼센트 인코딩합니다. |
| `LLM_MODEL` | 필수 | Ollama에 설치된 모델 이름을 태그까지 지정합니다. 예를 들어 `qwen3.5:9b-q4_K_M`을 사용합니다. |
| `OLLAMA_BASE_URL` | `http://127.0.0.1:11434` | Ollama 서버의 기본 주소입니다. 다른 호스트나 포트를 사용하면 서버 주소로 바꿉니다. |
| `LLM_TIMEOUT_SECONDS` | `30` | Ollama 클라이언트의 요청 시간 제한입니다. 단위는 초이며 1~120 범위를 허용합니다. |
| `DB_TIMEOUT_MS` | `10000` | PostgreSQL의 SQL 문 실행 시간 제한입니다. 단위는 밀리초이며 1000~60000 범위를 허용합니다. |
| `MAX_TOOL_CALLS` | `4` | 요청당 도구 호출 한도 설정입니다. 1~12 사이의 정수를 사용합니다. |
| `MAX_MODEL_CALLS` | `14` | 요청당 모델 호출 한도 설정입니다. 2~40 사이의 정수를 사용합니다. |

이미 셸이나 실행 환경에 설정된 변수는 `.env`보다 우선합니다. 빈 값으로 내보낸 변수에도 같은 우선순위가 적용됩니다. 환경 변수를 바꾼 뒤에는 실행 중인 서버를 재시작합니다. DB 비밀번호는 로컬 `.env`에만 저장합니다.

## 3. PostgreSQL과 Ollama 준비

PostgreSQL을 시작하고 `DATABASE_URL`에 적은 계정으로 `welfare_chatbot` DB에 접속할 수 있는지 확인합니다. 로컬에서 DB가 아직 없다면, DB 생성 권한이 있는 계정으로 `CREATE DATABASE welfare_chatbot;`을 실행합니다.

Ollama 앱을 실행하거나, 서버가 꺼져 있다면 별도 터미널에서 다음 명령을 실행합니다.

```bash
ollama serve
```

다른 터미널에서 설치된 모델을 확인합니다. 아래 모델이 목록에 없고 이 모델을 사용하려는 경우에만 다운로드합니다.

```bash
ollama list
ollama pull qwen3.5:9b-q4_K_M
```

## 4. FastAPI 서버 실행

```bash
uv run chatbot
```

서버는 `http://127.0.0.1:8000`에서 실행됩니다. [Swagger UI](http://127.0.0.1:8000/docs)에서 API 명세를 열 수 있습니다. 종료하려면 실행 중인 터미널에서 `Ctrl+C`를 누릅니다.

코드가 바뀔 때 서버를 자동으로 재시작하려면, 위 명령 대신 아래 개발용 명령을 실행합니다.

```bash
uv run uvicorn app.main:app --reload
```

## 5. DB와 모델 응답 확인

서버를 실행한 상태에서 다른 터미널에서 헬스 체크를 호출합니다.

```bash
curl -i http://127.0.0.1:8000/health
```

DB 연결과 LLM 설정이 정상이라면 HTTP 200과 다음 응답을 받습니다.

```json
{
  "db": "ready",
  "database": "welfare_chatbot",
  "llm": "available",
  "llm_live_verified": true,
  "device": "cpu",
  "ollama_device": "auto"
}
```

`/health`는 DB 연결과 Ollama `/api/show`의 모델 응답을 확인합니다.
`DEVICE=auto`는 시작 시 CUDA, MPS 순서로 텐서 연산을 검증하고, 사용 가능한 가속기가 없으면 CPU를 선택합니다.
`cpu`, `cuda`, `mps`를 직접 지정할 수 있습니다. 임베딩과 재정렬에는 검증한 장치를 사용합니다.
`DEVICE=cpu`를 명시하면 Ollama의 GPU 오프로딩을 끕니다. `auto`, `cuda`, `mps`에서는 Ollama 서버가 오프로딩을 결정합니다.

Ollama 모델의 실제 응답은 프로젝트에서 사용하는 팩토리를 호출해 별도로 확인합니다.

```bash
uv run python - <<'PY'
from app.core.models import make_model
from app.core.settings import load_settings

model = make_model(load_settings())
print(model.invoke("OK라고만 답해줘.", think=False).content)
PY
```

| 증상 | 확인할 항목 |
| --- | --- |
| `DB_UNAVAILABLE` | PostgreSQL 실행 여부, `DATABASE_URL`의 드라이버·접속 정보, `welfare_chatbot` DB 이름을 확인합니다. |
| `LLM_UNAVAILABLE` 및 `not_configured` | `LLM_MODEL`과 `OLLAMA_BASE_URL`이 비어 있는지, 셸에서 빈 값으로 설정했는지 확인합니다. |
| `CONFIG_INVALID` | 선택 변수의 숫자 형식과 허용 범위를 확인합니다. |
| 모델 호출 시 연결 오류 | Ollama가 실행 중인지, `OLLAMA_BASE_URL`의 호스트와 포트가 올바른지 확인합니다. |
| 모델을 찾을 수 없다는 오류 | `LLM_MODEL`이 `ollama list`에 표시되는 모델 이름과 태그에 정확히 일치하는지 확인합니다. |

### PostgreSQL 대화 이력 이관

기존 앱의 쓰기를 멈춘 후 같은 `DATABASE_URL` 및 `LANGGRAPH_AES_KEY`를 사용해
`uv sync`, `uv run python -m app.db.migrate_messages`를 실행하고 새 앱을 시작합니다.
이 명령은 체크포인트 테이블을 준비하고 대화 UUID별로 기존 메시지를 복사합니다.
다시 읽은 체크포인트와 원본의 내용·건수가 일치하면 한 트랜잭션에서
`messages` 테이블을 삭제합니다. 이미 이관된 DB에서 다시 실행할 수 있습니다.

사용자 발화, 답변, 생성 상태 및 상담 상태는 LangGraph 체크포인트에서 읽고 씁니다.
`client_sessions`는 쿠키 인증에, `conversations`는 소유권 확인, 대화 목록,
제목, 종료 상태와 동시 쓰기 제어에 사용합니다.
모든 인스턴스와 복구 환경에서 동일한 `LANGGRAPH_AES_KEY`를 사용하고 백업하세요.

### 새 환경에서 채팅 테이블 준비

대상 PostgreSQL 데이터베이스를 만든 뒤 `DATABASE_URL`을 설정하고 서버를 시작하면,
FastAPI가 요청을 받기 전에 현재 스키마의 세션·대화 테이블 2개와 LangGraph 테이블
4개를 확인합니다. 누락된 테이블, 컬럼, 이름이 지정된 제약 조건 및 인덱스는
한 트랜잭션에서 생성합니다. 필요한 DDL을 실행할 권한이 있어야 합니다.
이미 데이터가 있는 테이블에 기본값 없는 필수 컬럼이 누락된 경우에는 초기화가
롤백되며, 기존 행에 넣을 값을 정해 복구한 뒤 다시 시작해야 합니다.

같은 SQL을 서버 실행 전에 직접 적용할 수도 있습니다. 아래 예시는 PostgreSQL의
기본 접속 환경변수와 대상 DB 이름을 사용합니다.

```sh
psql -X -v ON_ERROR_STOP=1 -d welfare_chatbot -f sql/bootstrap.sql
```

기존 `messages` 테이블이 있는 환경에서는 위의 대화 이관 명령을 먼저 실행하세요.

## 복지 하이브리드 검색

`welfare_chatbot`의 중앙·지자체 목록과 상세 데이터를 검색 문서로 정리합니다.
P7에서 pgvector의 HNSW 코사인 검색과 ParadeDB `pg_search`의 한국어 2글자
ngram BM25를 실행하고, 두 순위를 Reciprocal Rank Fusion으로 합칩니다.
지자체 후보는 확인된 시·군·구와 해당 시·도의 광역 사업으로 제한합니다.

서버에 PostgreSQL 버전에 맞는 `vector`와 `pg_search` 확장이 필요합니다.
`pg_search`는 `shared_preload_libraries`에 추가한 뒤 PostgreSQL을 재시작해야 합니다.
`EMBEDDING_MODEL`과 `RERANKER_MODEL`에는 Hugging Face 모델 ID 또는 로컬 모델 디렉터리를 사용합니다.
`EMBEDDING_MODEL`을 비우면 하이브리드 모드에서는 BM25만 사용합니다. `RERANKER_MODEL`을 비우면 재정렬을 생략합니다.

| `RAG_SEARCH_MODE` | 검색 방식 |
| --- | --- |
| `hybrid` | BM25와 임베딩 순위 결합 |
| `bm25` | BM25만 사용 |
| `embedding` | 임베딩만 사용. `EMBEDDING_MODEL` 필수 |
| `none` | 기존 복지 DB 검색 사용 |

선택한 색인을 사용할 수 없으면 사용 가능한 검색 방식으로 진행하고, 둘 다 사용할 수 없으면 기존 복지 DB 검색을 사용합니다.
모델을 바꾸거나 복지 원본을 갱신한 뒤 색인을 다시 구축합니다.

```sh
python scripts/reindex_welfare.py
```

갱신은 변경된 문서의 임베딩만 다시 계산하고, 전체 문서 반영은 한 트랜잭션으로 처리합니다.
`--vector-only`와 `--bm25-only`로 두 단계의 구축을 따로 실행할 수 있습니다.

턴마다 `.rag-debug/`에 입력, 출력, LangGraph 노드 실행 순서, 실제 분류·생성
프롬프트, 검색 도구 호출, 후보 점수 및 근거를 담은 JSON 파일 하나를 저장합니다.
입력 필드에는 마스킹된 발화가 들어가고, 프롬프트는 모델에 전달한 내용이 기록됩니다.
콘솔의 `rag_debug` 로그에서 실행한 노드와 파일 경로를 확인할 수 있습니다.
이 디렉터리는 Git에서 제외합니다.

## 시나리오 평가

`evals/data/user_scenarios_v1.0.jsonl`을 직접 읽어 시나리오별로 새 통화 상태를
만들고, 사용자 발화를 순서대로 실제 메시지 HTTP API에 전달합니다. 문장 전체 일치 대신
기대 상태 7개 필드와 필수·금지 문구, 이관 요약의 줄 수, 텍스트 그래프의 출구를
검사합니다. 흐름(A)과 안전(B) 통과율을 따로 출력합니다.

```sh
uv run python -m tests.test_user_scenarios
uv run python -m tests.test_user_scenarios --live --case SC-17 --case SC-19
uv run python -m tests.test_user_scenarios --live --fast
uv run python -m tests.test_user_scenarios --live
```

첫 명령은 DB와 Ollama 없이 평가 데이터와 채점 로직을 검사합니다. `--live` 실행 전 같은 작업 디렉터리에서 `uv run python -m app.main`으로 서버를 시작합니다.
평가기는 기본적으로 `http://127.0.0.1:8000`에 접속하며, `--api-url`로 주소를 지정할 수 있습니다.
HTTP 응답의 메시지 ID와 서버의 로컬 `.rag-debug/` 파일을 연결해 내부 상태를 채점합니다.
실패가 있으면 종료 코드 1을 반환합니다. 인사,
침묵 타이머, P6·TTS, SIP BYE 등 음성 연동이 필요한 항목은 UAT로 출력합니다.

실제 실행은 시나리오 원문 전체, 예상 응답, 관측한 실제 응답, 상태와 불일치를
`outputs/eval-reports/`에 Markdown으로 기록합니다. `--report <경로>`로
새 파일의 위치를 지정할 수 있습니다.

`--live` 평가는 실행된 턴마다 `.rag-debug/`에 상세 JSON도 저장합니다.
Markdown의 **턴 실행 JSON** 링크에서 입력, 실제 응답,
상태 변화, 실행 노드, 호출한 모델 프롬프트와 검색 결과를 확인할 수 있습니다.
