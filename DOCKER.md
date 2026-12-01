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

환경변수별 기본값은 아래 [운영 환경변수](#운영-환경변수) 표를 참고한다. Windows 호스트에서 실행 중인 DB에 컨테이너가 접근할 때는 호스트명으로 `host.docker.internal`을 사용한다.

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

## 운영 Compose에 AI 서비스 추가하기

백엔드 담당자에게 **Dockerfile을 포함한 AI 저장소의 커밋 또는 해당 커밋으로 빌드한 이미지**, 이 문서, [.env.example](.env.example), [API 계약](README.md)을 전달한다. 앞의 `compose.test.yaml`과 `tests/docker/init.sql`은 개발 PC에서 임시 DB를 만드는 용도다. 운영에서는 기존 PostgreSQL 서비스와 데이터 볼륨을 사용한다.

### 이미지 준비와 내부 주소

배포할 커밋의 **AI 저장소 루트**에서 다음과 같이 빌드할 수 있다. 태그에 커밋을 넣으면 백엔드 담당자가 어떤 코드를 배포하는지 확인할 수 있다.

```sh
docker build -t gdgoc-ai:<커밋태그> .
```

`<커밋태그>`를 실제 커밋의 짧은 해시로 바꾼다. 운영 호스트에서 빌드하면 해당 로컬 태그를 사용하고, CI에서 빌드하면 팀 레지스트리에 게시한 전체 이미지 주소·태그 또는 digest를 사용한다. 현재 검증한 플랫폼은 Linux x86_64다.

### 기존 운영 Compose에 병합할 YAML 예시

아래 항목을 기존 파일의 `services`와 최상위 `volumes`에 각각 병합한다. 예시는 backend·postgres가 같은 프로젝트의 기본 네트워크에 있다는 가정이다. 기존 Compose가 명시적 네트워크를 사용하면 `ai.networks`에 **backend에서 AI로, AI에서 postgres로 연결 가능한 기존 네트워크**를 지정한다.

```yaml
services:
  ai:
    image: "${AI_IMAGE:?Set AI_IMAGE to the deployment image}"
    env_file:
      - "${AI_ENV_FILE:?Set AI_ENV_FILE to the private AI env file}"
    volumes:
      - ai_models:/models

volumes:
  ai_models: {}
```

- **Compose가 읽는 값**은 `AI_IMAGE`와 `AI_ENV_FILE`이다. 배포 셸 또는 Compose용 환경 파일에 설정한다. `AI_ENV_FILE`은 운영 호스트에 준비한 AI 전용 비공개 환경 파일의 경로다. 이 파일에 아래 앱 설정을 넣는다.
- **Spring에서 호출할 주소**는 위 서비스 이름 기준 `http://ai:8000`이다. 예를 들어 분실 매칭은 `POST http://ai:8000/ai/match/lost`다. 이미지가 Uvicorn을 `0.0.0.0:8000`, 워커 1개로 시작하므로 예시에는 호스트 포트 공개나 Caddy 라우팅을 넣지 않았다.
- **실행**은 백엔드 운영 Compose 폴더에서 한다. `docker compose config --quiet`로 설정을 확인한 뒤, 레지스트리 이미지를 쓰면 `docker compose pull ai`, 이어서 `docker compose up -d --no-deps ai`와 `docker compose logs -f ai`를 사용한다. 이 순서는 기존 DB가 이미 기동되어 있고 아래 확장·권한 준비가 끝났다는 전제다.

### 운영 환경변수

| 앱 변수 | 필요한 기능 / 미지정 시 동작 | 의미 |
|---|---|---|
| `DATABASE_URL` | 양방향 match에 필수. 미설정 시 DB 조회에서 503 | 예시 형식 `postgresql://<조회계정>:<비밀번호>@postgres:5432/<DB명>`. 실제 서비스명·내부 포트·DB명으로 대체하고 비밀번호의 URL 예약 문자는 인코딩한다 |
| `GEMINI_API_KEY` | 실제 Gemini 분류에 필수. 키 부재 또는 분류 실패 시 OTHER | match와 embed에서 사용하는 API 키. 마스킹은 로컬 모델 사용 |
| `GEMINI_MODEL` | 선택, 기본 `gemini-3.6-flash` | 분류에 호출할 모델 ID |
| `MASK_THREADS` | 선택, 미설정 시 ONNX Runtime 기본값 | OCR 스레드 수(양의 정수). 로컬 예제의 2는 운영 권장값이 아니며 할당 vCPU와 실측으로 결정 |
| `MASK_PRELOAD` | 선택, 기본 `false` | true이면 시작 시 OCR·얼굴 모델을 백그라운드에서 로드 |
| `MASK_JPEG_QUALITY` | 선택, 기본 90 | 마스킹 결과의 시작 JPEG 품질(50~100) |
| `MASK_MAX_BYTES` | 선택, 기본 1048576 | 마스킹 출력의 최대 바이트 수(최소 설정값 50000). 필요하면 품질·해상도를 낮춘다 |
| `MAX_IMAGE_BYTES` | 선택, 기본 앱 용량 제한 미설정 | 입력 이미지 파일의 최대 바이트 수(양의 정수) |
| `ALLOWED_IMAGE_FORMATS` | 선택, 기본 앱 허용 목록 미설정 | 허용할 PIL 이미지 형식을 JSON 배열로 지정. 예: `["JPEG","PNG"]` |

선택 설정에 기본값을 쓰려면 해당 줄을 생략한다. 운영 비밀번호와 Gemini 키는 이미지 빌드·Git과 분리해 런타임에 주입한다.

### 기존 DB와 모델 볼륨 준비

- **DB 버전과 역할.** 로컬 검증 조합은 PostgreSQL **17.12**, pgvector **0.8.7**, 이미지 `pgvector/pgvector:0.8.7-pg17`이다. 운영 PG17의 이미지 태그, 기존 데이터 보존·백업 및 교체 순서는 백엔드 담당자가 결정한다. pgvector가 설치된 이미지를 준비한 뒤 **실제 접속할 데이터베이스에서** 관리 계정으로 `CREATE EXTENSION IF NOT EXISTS vector;`를 수행한다. `SELECT extversion FROM pg_extension WHERE extname = 'vector';`로 확인할 수 있다.
- **AI 조회 계정.** 대상 DB에 로그인·`CONNECT`, 대상 스키마에 `USAGE`, `posts`와 `post_embeddings`에 `SELECT`가 필요하다. 현재 SQL은 스키마 접두어 없이 두 테이블과 `vector` 타입을 참조하므로 계정의 `search_path`에서 해석되어야 한다. 게시글과 768차원 임베딩은 `posts.id = post_embeddings.post_id`로 연결한다. 저장·갱신·삭제, 스키마 변경 및 확장 생성은 백엔드 관리 범위다.
- **첫 기동.** `ai_models:/models`가 같은 볼륨을 가리키고 UID 10001이 쓸 수 있어야 한다. 모델별 하위 경로는 위 [모델 캐시 표](#모델은-어디에-저장되나)를 참고한다. 빈 볼륨은 첫 다운로드를 위한 디스크 여유와 외부 HTTPS 접근이 필요하다. SigLIP2 초기화가 세 번 실패하면 서버 시작이 중단된다. `Application startup complete`는 API가 요청을 받을 수 있다는 뜻이며, 백그라운드 마스킹 준비나 DB·Gemini 연결 성공까지 보장하지 않는다.
- **연동 확인.** 백엔드와 같은 네트워크에서 `GET http://ai:8000/openapi.json`으로 주소를 확인한 뒤, 합성 입력으로 `/ai/mask`, `/ai/embed/lost`, `/ai/match/lost`를 호출해 JPEG 출력, Gemini 분류, 실제 DB 조회를 각각 확인한다. 캐시를 채운 뒤에도 실제 Gemini 분류에는 외부 통신이 필요하다. 운영 CPU·메모리 한도, OCR 스레드 수, 이미지 태그, 네트워크 이름과 재시작 정책은 배포 환경에서 협의한다.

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

테스트 컨테이너를 종료한 뒤에도 로컬 이미지 `gdgoc-ai:local`와 모델 볼륨 `gdgoc-ai-test_models`는 남는다. 현재 `ai` 저장소 루트에서 `docker compose -f compose.test.yaml up -d`로 다시 실행한다. 로컬 Compose는 해당 폴더의 `.env`를 읽고 DB 주소는 테스트용으로 지정한다.
