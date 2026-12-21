# 음성 기능(STT · TTS · 선응답) 환경 설정 및 사용 가이드

이 문서는 `welfare-chatbot-backend`에서 음성 입력(STT), 음성 합성(TTS), 선응답(`AckAgent`, P6), 그리고 독립 브라우저 테스트 UI(`tests/voice_demo/`)를 설치하고 실행하는 방법을 정리합니다.

> **핵심 설계 원칙**
> - 음성 모델(STT/TTS)이 설치되지 않은 PC에서도 기본 텍스트 API(`/api/v1/*`, `/health`)와 테스트는 영향 없이 정상 동작합니다.
> - STT 패키지는 `pyproject.toml`의 선택 의존성(`[project.optional-dependencies].voice`)으로 분리되어 있고, TTS는 별도 가상환경(`tts_worker/.venv`) 서브프로세스로 격리됩니다.
> - 대용량 바이너리(`lora_weights.safetensors`, `ref.wav`, 가상환경)는 Git에 포함하지 않으므로 아래 절차에 따라 로컬에 배치합니다.

---

## 1. 전체 구성 요약

| 구성 요소 | 엔드포인트 / 모듈 | 사용 모델·기술 | 실행 환경 |
|---|---|---|---|
| **STT (음성 입력)** | `WS /voice`<br>`app/api/voice.py`, `app/services/transcription.py` | Silero VAD + `CohereLabs/cohere-transcribe-2.0-nano` | 메인 `.venv` (`voice` 선택 의존성) |
| **TTS (음성 합성)** | `POST /tts`<br>`app/api/tts.py`, `app/services/tts.py`, `tts_worker/worker.py` | `openbmb/VoxCPM2` + 콜센터 LoRA 어댑터 | 별도 `tts_worker/.venv` (Python 3.12 + CUDA) |
| **P6 선응답** | `event: ack` (SSE)<br>`app/services/ack_agent.py`, `app/agent.py` | Ollama LLM (`ACK_MODEL` 미지정 시 `LLM_MODEL` 공유) | 메인 `.venv` (정상 비분노 RAG 턴에만 송출) |
| **독립 테스트 UI** | `tests/voice_demo/server.py` | `app.main` 무수정 래퍼 + `/api/v1` SSE + `/voice` + `/tts` | 테스트 시에만 별도 명령으로 실행 |

---

## 2. 사전 요구사항

- **OS**: Windows 10/11 (PowerShell) 또는 Linux
- **패키지 도구**: `uv` (권장), Python 3.13+(메인 백엔드) · Python 3.12(TTS 전용 `.venv`)
- **GPU**: NVIDIA GPU + CUDA 12.8 드라이버 권장 (RTX 40/50 시리즈 기준 실시간 스트리밍 `RTF < 1.0`)
  - GPU가 없어도 텍스트 백엔드는 정상 기동됩니다. 단, 실시간 TTS 스트리밍은 GPU 사용을 권장합니다.
- **Ollama**: 로컬 Ollama 서버 실행 및 채팅 모델(`LLM_MODEL`) 준비
- **PostgreSQL**: 기존 `welfare-chatbot-backend` `.env`의 `DATABASE_URL` 연결 상태

---

## 3. STT (음성 입력) 설치

STT는 `app/api/voice.py`와 `app/services/transcription.py`에서 호출 시점에만 패키지를 불러오는(lazy import) 구조입니다. 음성 입력을 사용할 환경에서만 설치하세요.

### 3-1. 선택 의존성 설치
```powershell
# 프로젝트 루트(welfare-chatbot-backend)에서 실행
uv sync --extra voice
```

### 3-2. Cohere Transcribe 2 Nano 지원용 `transformers` 설치 (필요 시)
`CohereLabs/cohere-transcribe-2.0-nano`의 `apply_transcription_request` 인터페이스가 배포판 `transformers` 버전에 없는 경우 최신 GitHub 메인 브랜치 버전을 설치합니다.
```powershell
uv pip install "git+https://github.com/huggingface/transformers.git"
```

### 3-3. STT 모델 캐시
- 최초 `WS /voice` 요청 시 Hugging Face Hub에서 아래 모델이 자동 다운로드되어 로컬 캐시에 저장됩니다.
  - `CohereLabs/cohere-transcribe-2.0-nano`
  - Silero VAD (`silero-vad` 패키지 내장)
- 폐쇄망·오프라인 환경이라면 사전에 Hugging Face 캐시를 받아 두세요.

---

## 4. TTS (VoxCPM2 + 콜센터 LoRA) 설치

TTS 워커(`tts_worker/worker.py`)는 메인 백엔드(Python 3.13+)와 의존성이 충돌하지 않도록 **`tts_worker/.venv` (Python 3.12)** 에서 서브프로세스로 동작합니다.

### 4-1. 전용 가상환경 생성 및 패키지 설치 (Windows CUDA 12.8 기준)
```powershell
# 1) tts_worker/.venv 생성 (Python 3.12)
uv venv tts_worker/.venv --python 3.12

# 2) CUDA 12.8용 PyTorch / torchaudio 설치
uv pip install --python tts_worker/.venv/Scripts/python.exe `
  torch==2.8.0+cu128 torchaudio==2.8.0+cu128 `
  --index-url https://download.pytorch.org/whl/cu128

# 3) TTS 워커 요구 패키지 설치
#    Windows에서 torchcodec 인덱스 충돌을 피하기 위해 unsafe-best-match 옵션을 함께 사용합니다.
uv pip install --python tts_worker/.venv/Scripts/python.exe `
  -r tts_worker/requirements.txt `
  --extra-index-url https://download.pytorch.org/whl/cu128 `
  --index-strategy unsafe-best-match
```

> Linux 환경에서는 `tts_worker/.venv/Scripts/python.exe` 대신 `tts_worker/.venv/bin/python`을 지정합니다.

### 4-2. VoxCPM2 베이스 모델 다운로드 (오프라인 로컬 캐시)
`tts_worker/worker.py`는 추론 시 `HF_HUB_OFFLINE=1` 및 `local_files_only=True`로 동작하므로, `tts_worker/adapters/callcenter/lora_config.json`에 지정된 리비전을 사전에 받아야 합니다.

```powershell
# huggingface-cli / hf CLI로 지정 리비전 다운로드
hf download openbmb/VoxCPM2 --revision 7936080b41163874f38610f46f438e2c0757f9fd
```

### 4-3. 콜센터 LoRA 가중치 및 참조 음성 파일 배치
Git에 포함되지 않는 3개 파일을 아래 위치에 복사합니다.

| 파일 | 배치 경로 (권장) | 비고 |
|---|---|---|
| 콜센터 LoRA 가중치 (`~69MB`) | `tts_worker/adapters/callcenter/lora_weights.safetensors` | 팀 공유 저장소에서 수령 (`lora_config.json`은 Git 포함) |
| 참조 음성 WAV | `tts_worker/ref/ref.wav` *(또는 프로젝트 루트 `ref.wav`)* | 상담원 음색 복제 기준 음성 |
| 참조 음성 대본 UTF-8 | `tts_worker/ref/ref.txt` *(또는 프로젝트 루트 `ref.txt`)* | `ref.wav`의 실제 발화 텍스트 |

> `worker.py`와 `app/services/tts.py`는 `tts_worker/ref/`를 우선 탐색하고, 없으면 프로젝트 루트의 `ref.wav`·`ref.txt`로 폴백합니다.

### 4-4. TTS GPU 동작 단독 확인
```powershell
tts_worker\.venv\Scripts\python.exe -c "import torch, voxcpm; print('cuda=', torch.cuda.is_available(), torch.__version__)"
```
`cuda= True 2.8.0+cu128`이 출력되면 정상입니다.

---

## 5. 환경변수 (`.env`) 설정

`.env.example`의 `# llm` 및 `# voice` 항목을 참고해 `.env`에 필요한 값을 설정합니다.

```dotenv
# llm
OLLAMA_KEEP_ALIVE=-1

# voice
STT_MODEL=CohereLabs/cohere-transcribe-2.0-nano  # STT 모델 ID (settings.py 중앙 관리)
ACK_MODEL=                  # 비워 두면 LLM_MODEL과 동일 모델 공유 (KV-Cache 재로딩 방지)
ACK_TIMEOUT_SECONDS=1.5     # 선응답 제한 시간 (초과 시 규칙 문구로 즉시 폴백)
ENABLE_TTS_WARMUP=false     # true로 켜고 tts_worker/.venv가 있을 때만 기동 시 TTS 예열
TTS_GAIN_DB=0               # 자동 음량 보정(-18 dBFS) 이후 추가 미세 조절 (dB)
TTS_INFERENCE_TIMESTEPS=4   # 스트리밍 실시간성 유지 스텝 (기본 4)
TTS_CFG_VALUE=2.2           # 발음 안정도 (기본 2.2)
```

- **TTS 워커 고급 튜닝 변수** (선택, 기본값으로 실시간성·품질 최적화 완료):
  - `TTS_INFERENCE_TIMESTEPS` (기본 `4`): 스트리밍 실시간성(`RTF 0.90~0.95`) 유지용. `6` 이상으로 높이면 실시간성이 깨져 끊김이 생길 수 있습니다.
  - `TTS_CFG_VALUE` (기본 `2.2`): 발음 안정도 조절.

---

## 6. 서버 실행 및 사용법

### 6-1. 일반 백엔드 API 서버 실행 (팀 기본 실행 방식)
```powershell
uv run uvicorn app.main:app --host 127.0.0.1 --port 8000
```
- `http://127.0.0.1:8000/`에서 정적 상담 화면을 엽니다. 통화 모드는 브라우저에서 발화 종료를 감지한 뒤 `POST /transcribe`로 16 kHz 모노 WAV를 전사하고, `/chat`의 NDJSON과 `/tts`의 PCM으로 자막과 음성을 재생합니다.
- `ENABLE_STT_WARMUP=true`와 `ENABLE_TTS_WARMUP=true`로 모델을 백그라운드에서 예열할 수 있습니다. TTS 예열은 통화 인사말도 캐시합니다.

### 6-2. 브라우저 음성·채팅 통합 테스트 실행 (`tests/voice_demo`)
`app/` 코드를 건드리지 않고 실제 `/api/v1/sessions` → `/api/v1/conversations` → `/api/v1/conversations/{id}/messages`(SSE `ack`/`delta`/`done`) + `/voice` + `/tts` 흐름을 브라우저에서 테스트할 때 사용합니다.

```powershell
# PowerShell (uv 사용 시)
uv run uvicorn tests.voice_demo.server:app --host 127.0.0.1 --port 8000

# uv가 PATH에 없는 PowerShell이라면 가상환경 파이썬으로 직접 실행
.\.venv\Scripts\python.exe -m uvicorn tests.voice_demo.server:app --host 127.0.0.1 --port 8000
```
- 실행 후 브라우저에서 `http://127.0.0.1:8000/` 접속
  - 마이크 버튼 클릭 → 말하기 → 0.7초 침묵 또는 30초 경과 시 자동 전사·전송
  - 상단 **새 대화** 버튼으로 새 `/api/v1/conversations` 세션을 시작할 수 있습니다.
  - 브라우저 마이크 API(`getUserMedia`, `AudioWorklet`)는 보안 정책상 **`localhost` / `127.0.0.1` 또는 `HTTPS`** 환경에서만 동작합니다.

---

## 7. 음성 API 요약 (프론트엔드 연동 참고)

### 7-1. `WS /voice` (실시간 STT)
- **입력(클라이언트 → 서버)**: 16 kHz · 모노 · 16-bit signed little-endian PCM 바이너리 프레임 (`512 samples = 1024 bytes` 단위)
- **출력(서버 → 클라이언트 JSON)**:
  - `{"type": "ready"}`: VAD 준비 완료, 녹음 송신 시작
  - `{"type": "processing"}`: 발화 종료 감지, 전사 진행 중
  - `{"type": "result", "text": "..."}`: 전사 완료 텍스트
  - `{"type": "error", "message": "..."}`: 무발화·형식 오류·모델 미설치 안내

### 7-2. `POST /tts` (음성 합성)
- **요청 Body**: `{"text": "안내 문장"}` (`1~3000`자)
- **실시간 스트리밍 모드**: 요청 헤더에 `Accept: audio/x-pcm` 포함
  - 응답: `Content-Type: audio/x-pcm`, 헤더 `X-Sample-Rate: 48000` (16-bit LE 모노 PCM 청크 스트림)
- **WAV 다운로드 모드**: 기본 `Accept` (`audio/wav`)
  - 응답: `Content-Type: audio/wav`
- **TTS 미설치 시 동작**: `tts_worker/.venv`가 없으면 `HTTP 503`을 반환하며, 텍스트 상담 API에는 영향을 주지 않습니다.

### 7-3. `POST /api/v1/conversations/{id}/messages` (`Accept: text/event-stream`)
- **SSE 이벤트 순서**:
  1. `event: started` — 사용자/어시스턴트 메시지 메타데이터
  2. `event: ack` *(조건부)* — P4/P5를 통과한 **정상 비분노 RAG 턴**에서만 선응답 문구(`{"text": "...", "kind": "..."}`) 송출 (위기·되묻기·분노·종료 시 미송출, DB 대화 이력 미포함)
  3. `event: delta` — 본응답 스트리밍 토큰
  4. `event: done` — 최종 `MessageGenerationResponse` (DB 저장 완료)

---

## 8. 트러블슈팅

| 증상 | 원인 | 해결 방법 |
|---|---|---|
| PowerShell에서 `uv` 명령 인식 안 됨 | `uv`가 현재 셸 PATH에 미등록 | `.\.venv\Scripts\python.exe -m uvicorn ...` 또는 `& "$env:USERPROFILE\.local\bin\uv.exe" ...` 사용 |
| `POST /tts` 호출 시 `503` / `FileNotFoundError` | `tts_worker/.venv` 미생성 | 4-1절 절차로 `tts_worker/.venv` 생성 및 패키지 설치 |
| Windows `uv pip install` 시 `torchcodec` 버전 충돌 | PyTorch `cu128` 인덱스에 Windows `torchcodec` 부재 | `--extra-index-url https://download.pytorch.org/whl/cu128 --index-strategy unsafe-best-match` 옵션 추가 |
| `Incomplete VoxCPM2 call-center LoRA checkpoint` | `lora_weights.safetensors` 누락 또는 경로 불일치 | `tts_worker/adapters/callcenter/lora_weights.safetensors` 파일 존재 확인 |
| VoxCPM2 모델 로드 실패 (`LocalEntryNotFoundError`) | `openbmb/VoxCPM2` 지정 리비전 미다운로드 | 4-2절 `hf download openbmb/VoxCPM2 --revision 7936080b41163874f38610f46f438e2c0757f9fd` 실행 |
| GPU VRAM 부족(OOM) 또는 첫 응답 지연 | Ollama + VoxCPM2 + STT가 VRAM 동시 점유 | `ollama stop <모델명>`으로 유휴 모델 해제 후 재실행, `ACK_MODEL`은 비워 `LLM_MODEL` 공유 권장 |
| 브라우저에서 마이크 버튼이 동작하지 않음 | 비보안 출처(`http://사설IP`) 접속 | `http://127.0.0.1:8000` 또는 `https://` 환경에서 접속 |
