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

### 메시지 체크포인트 설정

`.env`의 `LANGGRAPH_AES_KEY`에 UTF-8 기준 16, 24 또는 32바이트인 AES 키를 설정합니다. 기존 키가 있다면 그대로 사용합니다.
같은 DB를 사용하는 앱 인스턴스는 같은 키를 사용하며, DB 백업을 복원할 때도 이 키가 필요합니다.

```bash
uv run python -c "import secrets; print(secrets.token_urlsafe(24))"
```

#### 체크포인트 테이블 생성

설치된 LangGraph의 `PostgresSaver.setup()`이 `DATABASE_URL`에 지정된 DB에 다음 테이블과 인덱스를 생성합니다.

| 테이블 | 용도 |
| --- | --- |
| `checkpoint_migrations` | 적용한 스키마 마이그레이션 버전 |
| `checkpoints` | 체크포인트 상태와 메타데이터 |
| `checkpoint_blobs` | 암호화된 메시지 본문 등 채널 데이터 |
| `checkpoint_writes` | LangGraph의 중간 쓰기 데이터 |

테이블 생성이나 스키마 업데이트만 하려면 다음 명령을 실행합니다. 이 명령은 `messages` 테이블이 없어도 실행할 수 있고, 반복 실행할 수 있습니다.

```bash
uv run --locked python -m scripts.migrate_message_checkpoints --schema-only
```

#### 기존 메시지 본문 마이그레이션

`messages.content`가 있는 DB에서는 FastAPI 서버를 종료하고 DB를 백업한 뒤 아래 명령을 실행합니다. 이 명령에도 체크포인트 스키마 설정이 포함됩니다. 실행 계정에는 스키마에 테이블을 만들 권한과 `messages` 테이블을 변경할 권한이 필요합니다.

```bash
uv run --locked python -m scripts.migrate_message_checkpoints
```

마이그레이션은 기존 본문을 암호화된 PostgreSQL 체크포인트로 옮기고, 복호화 결과가 원문과 일치하면 같은 트랜잭션에서 `messages.content` 컬럼을 제거합니다. 본문 이관 중 오류가 발생하면 해당 트랜잭션이 롤백되므로 원인을 해결한 뒤 다시 실행할 수 있습니다.
메시지 ID, 순서와 생성 상태는 `messages`에 저장됩니다. 완료 후 FastAPI 서버를 시작하고 기존 대화의 메시지가 조회되는지 확인합니다.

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
  "llm": "configured",
  "llm_live_verified": false
}
```

`/health`는 DB에 연결해 현재 DB 이름을 확인하고, LLM 모델 이름과 서버 주소가 설정되어 있는지 확인합니다. Ollama에 실제 요청을 보내지 않으므로 `llm_live_verified`는 항상 `false`입니다.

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

## 복지 검색 인덱스 구축

Windows PowerShell에서 프로젝트 기본 가상환경(`.venv`)에 의존성을 설치합니다.

```powershell
uv sync --locked
```

BM25는 Kiwi(kiwipiepy)로 문서와 질문의 형태소를 추출하고 bm25s로 검색합니다.
두 패키지는 기본 의존성입니다. PostgreSQL은 공용 검색 테이블의 `vector` 열 때문에
BM25 전용 모드에서도 pgvector가 필요합니다. 재색인 시 누락된 확장은
`CREATE EXTENSION`으로 활성화합니다. 서버에 pgvector 파일과 설치 권한이 필요합니다.

```sh
uv run python scripts/install_search_extensions.py
uv run python scripts/reindex_welfare.py --bm25-only
```

첫 명령은 선택 사항입니다. 두 번째 명령은 임베딩 없이 문서와 BM25 색인을 갱신합니다.
앱은 첫 검색 때 프로젝트의 `.bm25/<세대 UUID>/`를 읽고, DB의
`public.welfare_bm25_state`가 변경되면 다음 검색에서 새 색인을 읽습니다.
별도 서버에는
현재 세대 폴더도 배포하세요. 이전 세대는 사용 중인 프로세스가 없을 때 정리할 수 있습니다.

임베딩과 BM25를 함께 구축하려면 `.env`의 `EMBEDDING_MODEL`에 Hugging Face 모델 ID
또는 로컬 모델 경로를 지정합니다. 아래 명령은 `DATABASE_URL`에 지정된 DB에서
중앙·지자체 복지 문서, BM25 및 코사인 거리 HNSW 인덱스를 구축합니다.

```sh
uv run --extra rag python scripts/reindex_welfare.py
```

`EMBEDDING_MODEL`을 비우면 BM25만 구축합니다. `--vector-only`는 임베딩과
HNSW만 갱신합니다. 이때 문서나 지역 범위가 바뀌면 기존 BM25 색인은 비활성화됩니다.
`--bm25-only`로 다시 구축하세요. `--device`로 임베딩 장치를 지정할 수 있습니다.

상담의 복지 검색은 `RAG_SEARCH_MODE=hybrid`가 기본입니다. 검색 문서가 준비되면
BM25와 코사인 벡터 검색에서 후보를 가져오고, 각 순위에 대해 `1 / (60 + 순위)`를
합산합니다. `RERANKER_MODEL`을 지정하면 상위 후보를 Cross-Encoder로 재채점합니다.
`bm25`와 `embedding`은 각각 한 방식만 사용하며, `none`은 기존 키워드 검색을
사용합니다. 선택한 검색의 인덱스를 사용할 수 없으면 기존 키워드 검색으로
진행합니다. 벡터 검색과 리랭커에는 서버 실행 환경에도 `rag` 의존성이 필요합니다.
벡터 검색은 색인 구축에 사용한 것과 같은 `EMBEDDING_MODEL`을 사용합니다.

검색 전에 현재 발화와 상담 슬롯, 최근 대화에서 생략된 제도를 확인합니다. 대상을
확정해야 하는 후속 질문에서 참조가 불명확하면 제도명을 되묻습니다. 독립 질의를
만든 뒤 제도 별칭이나 질문 목적을 이용해 변형을 최대 2개 추가합니다. 매달 받는
지원처럼 제도명이 없는 질문은 일반 검색어로 확장합니다. 각 채널에서는 문서별
최고 순위를 RRF에 사용하고, 리랭커에는 독립 질의를 전달합니다.

답변에는 서비스 ID가 있는 근거를 최대 3개 전달합니다. 기존 키워드 검색 결과는
40점 이상이어야 하며, 지자체 결과는 상담 슬롯에 시군구가 있을 때만 전달합니다.
최종 근거가 없으면 확인 불가 안내를 반환합니다.

### RAG 검색 진단

`.env`에 `RAG_SEARCH_DEBUG=true`를 설정하고 서버를 재시작합니다. 복지 검색이
실행된 요청마다 서버 콘솔에 `[RAG][단계][상태]` 이벤트가 출력되고,
`.rag-debug/search-<요청 ID 해시>.json`에 같은 이벤트가 저장됩니다. 콘솔 로그와
JSON의 `request_id`로 요청을 확인할 수 있습니다.
검색 전 단계는 `context_resolution`, `query_rewrite`, `query_expansion`으로
표시됩니다. 제도명이 불명확해 되묻는 요청은 이후 단계에 `skipped`를 표시합니다.
기본 콘솔 로그인 `turn_trace_done`의 `policies`에는 채택한 정책의 ID(`serv_id`),
이름(`serv_nm`), 원본 상세 URL(`url`)이 한 항목으로 표시됩니다. 원본 링크가
비어 있으면 `url`은 `null`입니다.

하이브리드 검색에서는 맥락 해소 결과와 질의 확장 수, 인덱스 확인, 질의별 임베딩,
BM25 점수, 코사인 유사도, RRF
점수, 리랭킹 점수와 최종 복지 서비스 ID를 기록합니다. 기존 키워드 검색을 사용한 경우에는
스키마 확인, 중앙·지자체 조회, 후보 정규화와 필터링, 최종 근거 선택을 기록합니다.
최종 `select_final_evidence` 이벤트의 `policies`에는 답변에 전달된 정책명, 지역,
지원 대상·내용, 신청 방법 등 검색 결과의 공개 정책 정보가 포함됩니다.
기본 진단은 질문 원문과 검색어 본문 없이 동작합니다. 로컬에서 원문과 모델 프롬프트까지
확인하려면 `RAG_SEARCH_DEBUG_PAYLOADS=true`도 설정하고 서버를 재시작합니다.
`raw_input`과 `input_guard`에서 입력 전후를, `context_rebuild`와
`context_rebuild_result`에서 최근 대화와 맥락 복원 전후의 슬롯을 확인할 수 있습니다.
`retrieval_input`에는 실제 검색에 넘긴 독립 질의와 변형 질의가 기록되며,
`intent_prompt`, `answer_prompt`, `regeneration_prompt`에는 해당 호출이
실행될 때 모델에 전달한 메시지가 기록됩니다. 이 옵션은 마스킹 전 원문과 대화 이력을
콘솔과 JSON에 기록하므로 로컬 디버깅에만 사용합니다.
