# Windows에서 AI 서버를 Docker로 실행하기

작업 폴더에 `Dockerfile`, `requirements.txt`, `app/`가 있어야 한다. Docker Desktop을 Linux 컨테이너 모드로 시작하고 이 폴더에서 PowerShell을 연다. **다섯 API를 처음 확인할 때는 아래 ‘샘플 DB로 테스트’부터 실행하는 것이 가장 간단하다.** 운영 서버나 Spring Boot 없이 동작한다.

## 이미지, 컨테이너, 볼륨

**이미지**는 Python, 라이브러리, 앱 코드를 묶은 실행 파일 세트다. **컨테이너**는 이미지로 실행한 프로세스다. **볼륨**은 컨테이너를 교체해도 보존되는 저장 공간이다. 이 서버는 모델 캐시를 `/models`에 보관한다.

| 파일 | 역할 |
|---|---|
| `Dockerfile` | Linux CPU 실행 이미지와 Uvicorn 시작 명령 |
| `.dockerignore` | 빌드에 보낼 파일을 앱 소스·프롬프트·의존성 목록으로 한정. Windows 가상환경, 모델, .env, Git 데이터, 실험 파일 제외 |
| `compose.test.yaml` | 개발 PC에서 AI와 일회용 PostgreSQL 17 + pgvector를 함께 실행 |
| `tests/docker/init.sql` | 테스트 DB에만 확장, 샘플 게시글 2개와 벡터, SELECT 전용 AI 계정을 준비 |
| `tests/docker/smoke.py` | 실제 HTTP로 QR 마스킹, 임베딩, 분류, 양방향 매칭 결과를 검사 |
| `.env.example` | 기존 설정 예시. 개인 설정은 Git에서 제외되는 `.env`에 보관 |

## 이미지 빌드와 설정

```powershell
docker version
docker compose version
docker build -t gdgoc-ai:local .
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
notepad .env
```

마지막 점은 현재 폴더를 빌드 대상으로 지정한다. 첫 빌드는 베이스 이미지와 Linux 라이브러리를 내려받는다. `.env` 수정에는 이미지 재빌드가 필요 없고, 환경을 다시 읽도록 컨테이너를 재생성한다. 실제 키가 있는 파일은 이 PC 또는 배포 서버의 비밀 저장소에서 관리한다.

- `DATABASE_URL`은 매칭에 필요한 DB 접속 문자열이다. 임베딩·마스킹만 확인할 때는 비워도 된다. Windows 호스트의 로컬 DB에 접근할 때 호스트명은 `host.docker.internal`, 같은 Compose 네트워크 안에서는 DB **서비스 이름**(예: `postgres`)을 쓴다. 컨테이너 안의 `127.0.0.1`은 해당 컨테이너 자신을 가리킨다.
- `GEMINI_API_KEY`와 `GEMINI_MODEL`은 기존 분류 설정이다. 키를 비우면 기존 정책대로 OTHER를 반환한다. 키를 넣은 상태에서 match/embed를 호출하면 요청마다 Gemini 분류 비용이 발생할 수 있다.
- `MASK_THREADS`는 OCR 스레드 수다. 예시 파일과 로컬 Compose 예제는 2를 사용한다. 운영 값은 할당 vCPU와 실측 지연을 보고 정한다. `MASK_PRELOAD`의 앱 기본값은 false며, true이면 서버 시작 때 백그라운드에서 마스킹 모델을 미리 읽는다. `MASK_JPEG_QUALITY`, `MASK_MAX_BYTES`, 업로드 제한도 기존 설정을 그대로 사용한다.

### Dockerfile의 주요 설정

| 설정 | 의미 |
|---|---|
| `FROM python:3.13-slim-bookworm` | 개발 환경과 같은 Python 3.13 계열의 Debian 경량 이미지 |
| `libgomp1` | Linux 네이티브 CPU 라이브러리가 사용하는 OpenMP 런타임. OpenCV는 기존 headless 패키지를 사용 |
| requirements 먼저 복사, CPU PyTorch 설치, 앱은 마지막에 복사 | 공식 CPU 인덱스에서 검증한 `torch==2.15.0+cpu`를 설치한다. 코드만 바꾸면 큰 의존성 설치 레이어를 재사용한다. 빌드 중 `pip check`, OpenCV·ONNX Runtime import, CUDA 미포함 여부도 검사한다 |
| `HF_HOME=/models/huggingface`와 모델 디렉터리 연결 | 아래 세 캐시를 하나의 이름 있는 볼륨에 보존 |
| `USER ai` | 서버를 일반 사용자(UID 10001)로 실행. 이미지가 모델 캐시의 초기 쓰기 권한을 준비 |
| `EXPOSE 8000`과 `--host 0.0.0.0 --workers 1` | Uvicorn이 컨테이너의 모든 인터페이스에서 수신한다. Windows에서 접근할 포트는 실행할 때 `-p`로 연결한다. 워커 하나가 모델을 공유한다 |

### 모델은 어디에 저장되나

| 모델 | 첫 실행 | 컨테이너 교체 후 |
|---|---|---|
| SigLIP2 Base 224 | 서버 시작 때 Hugging Face에서 processor와 가중치를 받음 | `/models/huggingface` 재사용 |
| RapidOCR | wheel에 포함된 기본 모델은 이미지에 남긴다. 빈 이름 있는 볼륨에는 초기 파일이 복사되며, 한국어 PP-OCRv5 인식 모델 등 필요한 추가 파일은 최초 로드 때 받는다 | 패키지의 기본 모델 디렉터리를 연결한 `/models/rapidocr` 재사용 |
| YuNet | 첫 마스킹 모델 로드 때 OpenCV Zoo에서 ONNX 파일을 받음 | 앱의 기본 마스킹 디렉터리를 연결한 `/models/yunet` 재사용 |

SigLIP2 전체를 이미지에 미리 넣으면 앱 배포 때마다 큰 이미지를 전송해야 한다. 현재 서버는 실행 시 다운로드하고 캐시를 읽는 구조여서 모델 전용 볼륨을 선택했다. 빈 볼륨으로 처음 띄울 때 Hugging Face, OCR 모델 호스팅, OpenCV Zoo로의 네트워크 접근이 필요하다. 환경을 교체할 때 **같은 볼륨 이름**을 사용한다. 빈 호스트 디렉터리를 `/models`에 바인드하면 이미지의 초기 모델과 권한이 가려질 수 있다. 모델·OCR 패키지를 업그레이드할 때는 새 볼륨으로 먼저 검증한다.

## 샘플 DB로 다섯 API 테스트

`.env`가 없어도 시작할 수 있다. 이 예제는 로컬 Compose 2.24 이상이 필요하다. AI의 DB 주소는 이 파일에서 테스트 DB로 지정한다. PostgreSQL은 호스트 포트를 열지 않으며 데이터는 메모리 파일시스템에만 저장한다. 테스트 DB를 중지하면 샘플 데이터는 사라지고 다음 기동 때 다시 준비된다. 모델은 별도 볼륨에 남는다.

```powershell
docker compose -f compose.test.yaml up -d --build
docker compose -f compose.test.yaml ps
docker compose -f compose.test.yaml logs -f ai
```

로그에 `Application startup complete`가 뜨면 Ctrl+C로 로그 보기만 종료한다. 브라우저에서 [Swagger UI](http://127.0.0.1:8000/docs)를 열고 `Try it out`을 누르면 각 요청을 직접 보낼 수 있다. 8000번 포트가 사용 중이면 PowerShell에서 `$env:AI_PORT='18000'`을 설정한 뒤 Compose를 기동하고 브라우저 주소도 변경한다.

```powershell
# 다섯 HTTP API 확인. 합성 QR을 가린 후 그 JPEG를 FOUND에 사용한다.
docker compose -f compose.test.yaml exec -T ai python tests/docker/smoke.py

# Gemini 키가 설정된 경우 실제 WALLET 분류까지 요구하려면 위 명령 끝에 --live 추가
# 기존 전체 테스트. 격리 DB의 임시 테이블에서 SQL을 검사한다.
docker compose -f compose.test.yaml exec -T -e TEST_DATABASE_URL=postgresql://ai_reader:local-reader-only@postgres:5432/ai_test ai python -m unittest discover -s tests -v
# 기존 테스트의 유료 Gemini 테스트도 실행하려면 위 명령의 'ai python' 앞에 -e RUN_GEMINI_LIVE=1 추가

docker compose -f compose.test.yaml down
```

| POST | 직접 보낼 때 | 확인할 응답 |
|---|---|---|
| `/ai/embed/lost` | JSON 물품명과 설명 | 768개 실수와 category |
| `/ai/embed/found` | multipart 이미지 한 장 | 768개 실수와 category |
| `/ai/match/lost` | 물품명·설명, 마지막 확인/분실 인지 시각, 좌표 | 샘플 조건에서 FOUND 101의 ID와 점수 |
| `/ai/match/found` | 이미지, 물품명, 습득 시각, 좌표 | 샘플 조건에서 LOST 102의 ID와 점수 |
| `/ai/mask` | multipart 이미지 한 장 | 마스킹된 JPEG 바이너리 |

정확한 샘플 시간·좌표와 점수 검증은 [HTTP 테스트](tests/docker/smoke.py)에 있다. Windows에서 텍스트 임베딩 하나만 호출하는 예시는 다음과 같다.

```powershell
$body = @{item_name='반지갑'; description='검은 가죽 지갑'} | ConvertTo-Json
$r = Invoke-RestMethod -Method Post -Uri 'http://127.0.0.1:8000/ai/embed/lost' -ContentType 'application/json; charset=utf-8' -Body ([Text.Encoding]::UTF8.GetBytes($body))
$r.category
$r.embedding.Count
```

## AI 단독 실행 및 교체

동일 포트를 쓰는 테스트 Compose가 있다면 먼저 `down`한다. DB를 준비한 경우 `.env`의 `DATABASE_URL`을 해당 DB의 조회 전용 계정으로 설정한다. 다음 명령은 로컬에만 8000번 포트를 열고, 위 테스트에서 채운 모델 볼륨을 재사용한다. 독립 캐시가 필요하면 `source=` 뒤에 새 이름을 지정한다.

```powershell
docker run -d --name gdgoc-ai --env-file .env --mount type=volume,source=gdgoc-ai-test_models,target=/models -p 127.0.0.1:8000:8000 gdgoc-ai:local
docker logs -f gdgoc-ai
docker stop gdgoc-ai
docker start gdgoc-ai
```

코드나 라이브러리를 변경했으면 새 이미지를 빌드한 뒤 기존 컨테이너를 교체한다. `docker start`는 기존 설정과 이미지를 그대로 사용한다.

```powershell
docker build -t gdgoc-ai:local .
docker stop gdgoc-ai
docker rm gdgoc-ai
# 위 docker run 명령을 같은 볼륨 이름으로 다시 실행
```

Compose 방식은 `docker compose -f compose.test.yaml up -d --build ai`로 교체할 수 있다. 캐시를 계속 쓸 때는 `docker compose down`에 `-v`를 붙이지 않는다.

## 백엔드 담당자에게 전달할 내용

- Dockerfile, .dockerignore, 전체 앱 소스·프롬프트와 requirements가 포함된 **같은 Git 커밋** 또는 그 커밋으로 빌드한 이미지 태그, 기존 API 계약, .env.example과 이 문서를 전달한다. 실제 비밀번호와 Gemini 키는 배포 환경에서 주입한다.
- 운영 Compose에 `ai` 서비스를 추가하고 backend 및 postgres와 같은 네트워크에 연결한다. 서비스 이름이 `ai`이면 Spring의 내부 base URL은 `http://ai:8000`이다. 내부 통신만 필요하면 AI 호스트 포트 공개나 Caddy 경로는 필요하지 않다.
- AI의 `DATABASE_URL`에는 실제 DB 서비스 이름과 조회 전용 계정을 사용한다. PostgreSQL 17용 pgvector 이미지 선택, 기존 데이터 보존, 대상 DB의 vector 확장 활성화, 스키마·마이그레이션과 권한 부여는 백엔드 담당자가 진행한다. 테스트용 SQL·계정은 로컬 fixture 전용이다.
- `/models`에 지속 볼륨을 연결하고 최초 모델 다운로드 및 Gemini 호출을 위한 외부 통신을 허용한다. 배포 아키텍처, 볼륨 여유 공간, 실제 vCPU·RAM, 워커/스레드 수와 마스킹 선로딩 여부는 대상 서버에서 협의·측정한다. 이 구성은 워커 1개이며 컨테이너 CPU·메모리 제한을 고정하지 않는다.

## 로컬 검증 기록

2026-12-01에 Windows의 Docker Desktop Linux x86_64 엔진에서 확인했다. 기준 앱은 원격 main의 `86c6ddb`다.

| 항목 | 확인 결과 |
|---|---|
| 이미지 | Python 3.13.18, torch 2.15.0+cpu, CUDA 없음, OpenCV 5.1.0, ONNX Runtime 1.32.0, 일반 사용자 ai. Docker가 보고한 로컬 이미지 크기는 약 2.27 GB |
| 기존 테스트 | 실제 Gemini 호출과 격리 DB 테스트를 포함해 32/32 통과. PostgreSQL 17.12, vector 확장 0.8.7 |
| HTTP | 다섯 경로 모두 200. 합성 QR이 반환 JPEG에서 판독되지 않았고, 텍스트·이미지가 각각 단위 길이 768차원 벡터를 반환했다. 실제 Gemini 텍스트 분류는 WALLET. 양방향 match의 ID와 점수가 fixture에서 계산한 기대값과 일치 |
| 단독 실행 | Compose 없이 별도 컨테이너를 띄워 Windows의 공개 포트에서 OpenAPI와 텍스트 임베딩 확인 |
| 캐시 | 새 컨테이너에 같은 볼륨을 연결하고 모든 네트워크를 차단해 SigLIP2 실제 추론과 RapidOCR·YuNet 초기화 성공. 첫 실행 후 Hugging Face 캐시 약 1.5 GiB, OCR 약 31 MiB, YuNet 약 232 KiB |
| 남은 배포 검증 | 운영 서버 아키텍처·CPU·RAM, 실제 처리량·지연, 운영 DB 권한 및 마이그레이션, Spring Boot/Caddy 연동. 합성 QR 테스트로 실제 사진의 모든 개인정보 탐지율을 평가할 수는 없다 |

테스트 컨테이너를 종료한 뒤에도 로컬 이미지 `gdgoc-ai:local`와 모델 볼륨 `gdgoc-ai-test_models`는 남는다. 이 PC에서는 `ai-docker` 폴더에서 샘플 Compose를 다시 기동할 수 있다. 기존 형제 폴더 `ai`의 Gemini 설정을 사용하려면 `docker compose --env-file ..\ai\.env -f compose.test.yaml up -d`를 사용한다. 테스트용 DB 주소는 Compose에서 지정한 값이 우선한다.
