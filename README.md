# Unified-Infer (DeepSeek + Qwen) — Quickstart

이 브랜치는 DeepSeek(V3/R1)와 Qwen 모델을 같은 워크플로우로 다루기 위한 스캐폴딩(코드/스크립트/매니페스트)을 포함합니다.
목표: 모델 변환 → (선택) FP8→BF16 변환 → (선택) GPTQ 양자화 → 로컬/컨테이너 배포(Transformers / vLLM / FastChat)까지의 파이프라인을 간단히 호출.

중요
- 대형 모델 체크포인트(GB~TB)는 이 저장소에 직접 커밋하지 않았습니다. 대신 모델 허브(Hugging Face / ModelScope)에서 안전하게 내려받는 스크립트와 매니페스트를 제공합니다.
- 다운로드 전에 디스크 여유, 네트워크, Hugging Face 토큰(HF_TOKEN) 등을 반드시 확인하세요.

설치
1. 가상환경 생성

```bash
python -m venv .venv
source .venv/bin/activate
```

2. 패키지 설치

```bash
pip install -r requirements.txt
```

사용 예시
- DeepSeek FP8 → BF16 변환
```bash
python run_infer.py deepseek-cast --fp8-path /path/to/deepseek_fp8 --bf16-out /path/to/deepseek_bf16
```

- DeepSeek 변환(샤딩)
```bash
python run_infer.py deepseek-convert --hf-ckpt /path/to/deepseek_hf --save /path/to/demo_ckpt --n-experts 256 --mp 16
```

- Qwen 양자화 (AutoGPTQ)
```bash
python run_infer.py qwen-gptq --model-dir /path/to/qwen_checkpoints --calib-data calib.json --out /path/to/qwen_gptq --bits 4
```

- 간단 서빙 (Transformers)
```bash
python run_infer.py serve --backend transformers --model-path /path/to/model --port 8000
```

모델 다운로드 (예)
- 모델 목록과 권장 정밀도는 `models.json`에 있고, `download_models.sh`로 자동으로 내려받을 수 있습니다.

더 필요한 것
- GitHub Actions로 자동화(다운로드→S3 업로드 등)를 원하시면 S3 자격증명 또는 HF 토큰을 GitHub Secrets에 추가해 주세요.
