"""로컬 VoxCPM2 프로세스. 표준 입출력으로 JSON 한 줄씩 주고받는다."""
import base64
import json
import math
import os
import re
import sys
import wave
from functools import cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# 목표 활성 발화 음량(-18 dBFS: 일반 음성 안내 기준)과 클리핑 방지 소프트 리미터 파라미터
TARGET_ACTIVE_DBFS = -18.0
MAX_AUTO_GAIN = 12.0
SOFT_LIMIT_THRESHOLD = 0.85
SOFT_LIMIT_CEILING = 0.98
# 스트리밍 실시간성(RTF < 1.0, 끊김 0)을 위해 기본 스텝 4 유지 (비스트리밍 인사말은 8 사용)
DEFAULT_INFERENCE_TIMESTEPS = int(os.getenv("TTS_INFERENCE_TIMESTEPS", "4") or "4")
DEFAULT_CFG_VALUE = float(os.getenv("TTS_CFG_VALUE", "2.2") or "2.2")

_DIGIT_KO = {"0": "공", "1": "일", "2": "이", "3": "삼", "4": "사", "5": "오", "6": "육", "7": "칠", "8": "팔", "9": "구"}
_SINO_DIGITS = ["", "일", "이", "삼", "사", "오", "육", "칠", "팔", "구"]
_SINO_SMALL = ["", "십", "백", "천"]
_SINO_LARGE = ["", "만", "억", "조"]
# 복지·긴급 상담에서 아라비아 숫자로 자주 나오는 공식 단축번호 (한 자리씩 읽어야 자연스러움)
_HOTLINE_RE = re.compile(r"(?<![0-9])(129|109|112|119|132|1350|1366|1397|120)(?![0-9])")
_HYPHEN_PHONE_RE = re.compile(r"(?<![0-9])(\d{2,4})-(\d{3,4})(?:-(\d{4}))?(?![0-9])")
_NUMBER_RE = re.compile(r"(?<![0-9])(\d{1,3}(?:,\d{3})+|\d+)(?:\.(\d+))?")
_UNIT = r"(?:만\s*원|억\s*원|천\s*원|원|년|개월|세|명|퍼센트)"


def _digits_to_korean(digits: str) -> str:
    return "".join(_DIGIT_KO.get(ch, ch) for ch in digits)


def _int_to_sino_korean(num: int) -> str:
    if num == 0:
        return "영"
    if num >= 10 ** 16:
        return _digits_to_korean(str(num))
    parts: list[str] = []
    group_idx = 0
    while num > 0:
        group = num % 10000
        num //= 10000
        if group:
            chunk = []
            for pos in range(4):
                d = (group // (10 ** pos)) % 10
                if not d:
                    continue
                if d == 1 and pos > 0:
                    chunk.append(_SINO_SMALL[pos])
                else:
                    chunk.append(_SINO_DIGITS[d] + _SINO_SMALL[pos])
            group_str = "".join(reversed(chunk))
            if group == 1 and group_idx == 1 and not parts:
                parts.append(_SINO_LARGE[group_idx])
            else:
                parts.append(group_str + _SINO_LARGE[group_idx])
        group_idx += 1
    return "".join(reversed(parts))


def normalize_korean_tts(text: str) -> str:
    """한국어 TTS 발음 붕괴(숫자·전화번호·기호)를 막기 위해 읽기 쉬운 한글 표현으로 정규화한다."""
    text = re.sub(r"(?m)^[ \t]{0,3}(?:#{1,6}|[-*])[ \t]+", "", text)
    text = text.replace("**", "").replace("`", "")
    # 가운뎃점·물결표·슬래시·퍼센트 정리
    text = text.replace("·", " ").replace("ㆍ", " ")
    text = re.sub(r"\s*~\s*", "에서 ", text)
    text = text.replace("%", " 퍼센트")
    text = re.sub(r"\(([^()]{1,40})\)", r", \1, ", text)
    # 1) 하이픈 포함 전화번호 (예: 1577-1389 -> 일오칠칠에 일삼팔구)
    def _phone_sub(m: re.Match) -> str:
        groups = [g for g in m.groups() if g]
        spoken = [_digits_to_korean(g) for g in groups]
        if len(spoken) == 2:
            return f"{spoken[0]}에 {spoken[1]}"
        return f"{spoken[0]} {spoken[1]}에 {spoken[2]}"

    text = _HYPHEN_PHONE_RE.sub(_phone_sub, text)
    # 2) 129, 109, 112, 119, 132, 1397 등 공식 상담·긴급번호 -> 자릿수별 한글 발음
    text = re.sub(r"(?<=\d)[ \t]+(?=" + _UNIT + ")", "", text)

    def _hotline_sub(m: re.Match) -> str:
        # 120만원, 129,000원 등은 상담 전화번호가 아니다.
        if re.match(_UNIT + r"|[,.]\d", text[m.end():]) or re.search(r"\d[,.]$", text[:m.start()]):
            return m.group()
        return " ".join(_digits_to_korean(m.group()))

    text = _HOTLINE_RE.sub(_hotline_sub, text)
    # 3) 나머지 일반 숫자 (예: 만 65세 -> 만 육십오세, 70 퍼센트 -> 칠십 퍼센트, 30만원 -> 삼십만원)
    def _num_sub(m: re.Match) -> str:
        int_str = m.group(1).replace(",", "")
        frac = m.group(2)
        if len(int_str) > 1 and int_str.startswith("0"):
            spoken = _digits_to_korean(int_str)
        else:
            spoken = _int_to_sino_korean(int(int_str))
        if frac:
            return f"{spoken} 점 {_digits_to_korean(frac)}"
        return spoken

    text = _NUMBER_RE.sub(_num_sub, text)
    # 4) 공백·중복 쉼표 정리 및 문장 끝 마침표 보정 (EOS 안정화)
    text = re.sub(r"\s*,\s*(?:,\s*)+", ", ", text)
    text = re.sub(r"\s+,", ",", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text).strip().rstrip(", ")
    if text and text[-1] not in ".!?。！？":
        text += "."
    return text


def _compute_output_gain(wav_path: str) -> float:
    """참조 음성(ref.wav)의 활성 발화 RMS를 기준으로 목표 음량(-18 dBFS) 고정 게인을 계산한다."""
    import numpy as np

    extra_db = float(os.getenv("TTS_GAIN_DB", "0") or "0")
    base_gain = 1.0
    try:
        with wave.open(wav_path, "rb") as wav:
            if wav.getsampwidth() == 2 and wav.getnframes() > 0:
                samples = np.frombuffer(wav.readframes(wav.getnframes()), dtype="<i2").astype(np.float64) / 32768.0
                peak = float(np.max(np.abs(samples)))
                if peak > 1e-6:
                    active = samples[np.abs(samples) > peak * 0.05]
                    if active.size > 0:
                        active_rms = float(np.sqrt(np.mean(active ** 2)))
                        active_db = 20.0 * math.log10(max(active_rms, 1e-9))
                        needed_db = TARGET_ACTIVE_DBFS - active_db
                        base_gain = max(1.0, min(MAX_AUTO_GAIN, 10.0 ** (needed_db / 20.0)))
    except Exception:
        base_gain = 1.0
    return max(0.25, min(MAX_AUTO_GAIN * 1.5, base_gain * (10.0 ** (extra_db / 20.0))))


def _apply_gain_and_limiter(audio, gain: float):
    """고정 게인을 적용하고 임계값(0.85) 초과 피크만 부드럽게 눌러 클리핑·찢어짐을 방지한다."""
    import numpy as np

    boosted = audio * gain
    abs_val = np.abs(boosted)
    over = abs_val > SOFT_LIMIT_THRESHOLD
    if np.any(over):
        headroom = SOFT_LIMIT_CEILING - SOFT_LIMIT_THRESHOLD
        compressed = SOFT_LIMIT_THRESHOLD + headroom * np.tanh((abs_val[over] - SOFT_LIMIT_THRESHOLD) / headroom)
        boosted = boosted.copy()
        boosted[over] = np.sign(boosted[over]) * compressed
    return boosted


def _estimate_max_patches(chunk: str) -> int:
    """한국어 발화 속도(약 0.75~0.95 patches/char) 기준으로 끝 환각 폭주를 막는 패치 상한을 계산한다."""
    non_space = len(re.sub(r"\s+", "", chunk))
    # 일반 발화 대비 약 30% 여유 + 1.3초 버퍼를 주되 무한 중얼거림을 원천 차단
    return max(14, min(320, int(non_space * 1.18) + 8))


def _resolve_reference_files() -> tuple[Path, Path]:
    """참조 음성·대본 경로를 탐색한다 (`tts_worker/ref/` 우선, 루트 `ref.wav`/`ref.txt` 폴백)."""
    tts_ref_dir = Path(__file__).resolve().parent / "ref"
    wav_path = tts_ref_dir / "ref.wav" if (tts_ref_dir / "ref.wav").is_file() else ROOT / "ref.wav"
    txt_path = tts_ref_dir / "ref.txt" if (tts_ref_dir / "ref.txt").is_file() else ROOT / "ref.txt"
    return wav_path, txt_path


def enable_decoder_graph(model):
    """Replay only the fixed-shape diffusion solve in this single-request worker."""
    import torch

    decoder = getattr(model, "feat_decoder", None)
    solve = getattr(decoder, "solve_euler", None)
    if not solve or not torch.cuda.is_available() or os.getenv("TTS_CUDA_GRAPH", "1") == "0":
        return
    graph = None
    static = {}
    output = None
    signature = None

    def replay(*args, **kwargs):
        nonlocal graph, output, signature
        # Noise is generated outside solve_euler and copied afresh for every patch.
        span = kwargs.get("t_span")
        if args or span is None or not span.is_cuda or span.numel() != DEFAULT_INFERENCE_TIMESTEPS + 1:
            return solve(*args, **kwargs)
        key = tuple((k, v.shape, v.dtype, v.device) if torch.is_tensor(v) else (k, v)
                    for k, v in kwargs.items())
        if signature is not None and signature != key:
            return solve(**kwargs)
        try:
            if graph is None:
                signature = key
                static.update({k: v.clone() if torch.is_tensor(v) else v for k, v in kwargs.items()})
                stream = torch.cuda.Stream(device=span.device)
                current = torch.cuda.current_stream(span.device)
                stream.wait_stream(current)
                with torch.cuda.stream(stream):
                    for _ in range(3):
                        reference = solve(**static)
                current.wait_stream(stream)
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, stream=stream):
                    output = solve(**static)
                graph.replay()
                if not torch.equal(reference, output):
                    raise RuntimeError("CUDA graph output mismatch")
                print("VoxCPM2 decoder CUDA graph ready", file=sys.stderr, flush=True)
            else:
                for k, v in kwargs.items():
                    if torch.is_tensor(v):
                        static[k].copy_(v)
                graph.replay()
            return output.clone()
        except RuntimeError as exc:
            decoder.solve_euler = solve
            print(f"Decoder graph unavailable: {exc}", file=sys.stderr, flush=True)
            return solve(**kwargs)

    decoder.solve_euler = replay


@cache
def load_voice():
    import torch
    from huggingface_hub import snapshot_download
    from voxcpm import VoxCPM
    from voxcpm.model.voxcpm2 import LoRAConfig

    torch.set_num_threads(min(8, os.cpu_count() or 1))
    adapter_dir = Path(__file__).resolve().parent / "adapters" / "callcenter"
    config = json.loads((adapter_dir / "lora_config.json").read_text(encoding="utf-8"))
    base_path = snapshot_download(config["base_model"], revision=config["base_model_revision"], local_files_only=True)
    model = VoxCPM.from_pretrained(
        base_path, device="auto", optimize=False, load_denoiser=False, local_files_only=True,
        lora_config=LoRAConfig(**config["lora_config"]),
    ).tts_model
    loaded, skipped = model.load_lora_weights(str(adapter_dir))
    expected = {name for name, _ in model.named_parameters() if "lora_" in name}
    if not loaded or skipped or set(loaded) != expected:
        raise RuntimeError("Incomplete VoxCPM2 call-center LoRA checkpoint")
    print(f"VoxCPM2 call-center LoRA loaded ({len(loaded)} tensors)", file=sys.stderr, flush=True)
    wav_path, txt_path = _resolve_reference_files()
    wav = str(wav_path)
    prompt = txt_path.read_text(encoding="utf-8-sig").strip()
    if not prompt:
        raise ValueError("empty reference transcript")
    gain = _compute_output_gain(wav)
    print(f"VoxCPM2 output auto-gain: {gain:.2f}x ({20.0 * math.log10(gain):+.1f} dB)", file=sys.stderr, flush=True)
    with torch.inference_mode():
        reference = model.build_prompt_cache(prompt_text=prompt, prompt_wav_path=wav, reference_wav_path=wav)
    enable_decoder_graph(model)
    return model, reference, gain


def _condition_parts(sentence: str):
    """Keep a long condition from swallowing the following benefit amount."""
    if len(re.sub(r"\s", "", sentence)) >= 38:
        for match in re.finditer(r"(?:으면|이라면|이면|하는 경우|할 경우)[,，]?\s+", sentence):
            condition = sentence[:match.end()].rstrip(" ,，")
            result = sentence[match.end():]
            if (len(condition) >= 16 and len(result) >= 12
                    and re.search(r"(?:원|년|세|퍼센트)", condition)
                    and re.search(r"(?:원|퍼센트|개월|지원|지급)", result)):
                yield condition + "."
                yield result
                return
    yield sentence


def speech_chunks(text):
    text = normalize_korean_tts(text)
    # 3문장 이상 한꺼번에 넣으면 VoxCPM2가 끝(EOS)을 놓쳐 꼬리 환각이 생기므로 문장 단위로 나눈다.
    raw_parts = [p.strip() for p in re.split(r"(?<=[.!?。！？])\s+|\n+", text) if p.strip()]
    merged: list[str] = []
    for part in raw_parts:
        # 18자 미만 짧은 문장(예: "네.", "번호는 일이구입니다.")은 앞 문장이 55자 이하일 때만 합친다.
        if merged and len(part) < 18 and len(merged[-1]) + len(part) <= 75:
            merged[-1] = f"{merged[-1]} {part}"
        else:
            merged.append(part)

    limit = 95
    for part in merged:
        while len(part) > limit:
            end = limit
            for boundary in (r"(?<=[,，])\s+", r"\s+"):
                matches = list(re.finditer(boundary, part[:limit + 1]))
                if matches:
                    end = matches[-1].start()
                    break
            piece = part[:end].strip()
            if piece:
                yield piece
            part = part[end:].lstrip()
        if part:
            yield from _condition_parts(part)


def stream_pcm(model, prompt, chunks, gain: float = 1.0, streaming: bool = True):
    import numpy as np

    for index, chunk in enumerate(chunks):
        if index:
            # 문장 사이 자연스러운 호흡 간격(0.18초)
            yield bytes(2 * int(model.sample_rate * 0.18))
        # ref.txt 끝에 공백이 없어 prompt_text + target_text 결합 시 앞 공백을 넣어 토큰 경계를 분리한다.
        target = " " + chunk.lstrip()
        max_len = _estimate_max_patches(chunk)
        if streaming:
            gen = model.generate_with_prompt_cache_streaming(
                target_text=target,
                prompt_cache=prompt,
                max_len=max_len,
                inference_timesteps=DEFAULT_INFERENCE_TIMESTEPS,
                cfg_value=DEFAULT_CFG_VALUE,
                retry_badcase_ratio_threshold=3.2,
            )
            voiced_patches = 0
            silent_patches = 0
            try:
                for samples, _, _ in gen:
                    audio = samples.reshape(-1).float().cpu().numpy()
                    if not audio.size:
                        continue
                    leveled = _apply_gain_and_limiter(audio, gain)
                    patch_rms = float(np.sqrt(np.mean(leveled ** 2)))
                    if patch_rms >= 0.015:
                        voiced_patches += 1
                        silent_patches = 0
                    elif voiced_patches >= 3:
                        silent_patches += 1
                        # 긴 문장 중간의 짧은 쉼을 발화 종료로 오인하지 않는다.
                        min_voiced = int(len(chunk.replace(" ", "")) * 0.60)
                        if silent_patches >= (3 if voiced_patches >= min_voiced else 6):
                            break
                    yield np.clip(np.rint(leveled * 32768), -32768, 32767).astype("<i2").tobytes()
            finally:
                gen.close()
        else:
            # 인사말 WAV 등 비스트리밍 요청은 환각(길이 폭주) 자동 재시도를 켜서 음질을 보장한다.
            samples, _, _ = next(
                model._generate_with_prompt_cache(
                    target_text=target,
                    prompt_cache=prompt,
                    max_len=max_len,
                    inference_timesteps=max(DEFAULT_INFERENCE_TIMESTEPS, 8),
                    cfg_value=DEFAULT_CFG_VALUE,
                    retry_badcase=True,
                    retry_badcase_max_times=2,
                    retry_badcase_ratio_threshold=3.2,
                    streaming=False,
                )
            )
            audio = samples.reshape(-1).float().cpu().numpy()
            if audio.size:
                leveled = _apply_gain_and_limiter(audio, gain)
                yield np.clip(np.rint(leveled * 32768), -32768, 32767).astype("<i2").tobytes()


def main():
    # 모델과 네이티브 라이브러리의 출력이 프로토콜에 섞이지 않도록 한다.
    protocol = os.fdopen(os.dup(sys.stdout.fileno()), "w", encoding="ascii", newline="\n")
    os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
    sys.stdin.reconfigure(encoding="utf-8")
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TQDM_DISABLE"] = "1"
    for line in sys.stdin:
        try:
            payload = json.loads(line)
            chunks = list(speech_chunks(payload["text"]))
            if not chunks:
                raise ValueError("empty speech")
            streaming = bool(payload.get("streaming", True))
            model, prompt, gain = load_voice()
            print(json.dumps({"sample_rate": model.sample_rate}), file=protocol, flush=True)
            for pcm in stream_pcm(model, prompt, chunks, gain, streaming=streaming):
                print(json.dumps({"pcm": base64.b64encode(pcm).decode("ascii")}), file=protocol, flush=True)
            response = {"done": True}
        except Exception as exc:
            print(f"VoxCPM2: {type(exc).__name__}", file=sys.stderr, flush=True)
            response = {"error": "SYNTHESIS_FAILED"}
        print(json.dumps(response), file=protocol, flush=True)


if __name__ == "__main__":
    main()
