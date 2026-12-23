# ARGOS Lab

**0.13.0** · 단일 종목과 다종목 전략을 학습하고, 저장한 정책을 재생해 비교하는 독립 연구 도구다. [공개 소스 받기](#받아오기) · [알고리즘 개발 지침](RL_ALGORITHM_GUIDE.md) · [단일 종목 일봉 PPO 실습](DEVELOPMENT.md#단일-종목-일봉-ppo-인수-시험)

## 소스 개발용 Python 환경

[알고리즘별 가상환경과 패키지 승인](ENVIRONMENTS.md)에서 프로젝트별 의존성 관리 절차를 확인할 수 있다.

[기준 버전](.python-version)은 Windows x64 CPython 3.13.9이며 [지원 범위](pyproject.toml)는 3.12~3.13이다. 저장소 루트에서 PowerShell 7으로 `.\setup.ps1`을 실행하면 [기본 의존성](requirements.txt)을 새 `.venv`에 설치하고 검사한다. 다른 인터프리터는 `-PythonExe D:\Python313\python.exe`로 지정한다. 기존 경로는 변경하지 않는다. 별도 경로는 `-Environment D:\venvs\argos-lab`, 오프라인 휠 폴더는 `-Wheelhouse D:\wheels`로 선택한다.

스크립트를 실행할 수 없다면 `py -3.13 -m venv .venv` 후 `.\.venv\Scripts\python.exe -m pip install -r requirements.txt`를 실행한다. 아래 예시의 `python` 자리에 가상환경의 `.\.venv\Scripts\python.exe`를 사용한다.

`-Profile dev`는 [개발·시험](requirements-dev.txt)용 `.venv-dev`를 만든다. `-Profile build`는 [빌드](requirements-build.txt)용 `.venv-build`를 만든다. 브라우저 시험에는 Microsoft Edge, 빌드에는 .NET Framework 4의 csc.exe가 필요하다.

학습 환경은 `.\setup.ps1 -Profile cpu` 또는 `.\setup.ps1 -Profile cu128`로 따로 만든다. 준비한 학습기를 사용하려면 실행할 셸에서 `$env:ARGOS_LAB_PYTHON = (Resolve-Path .\.venv-cpu\Scripts\python.exe).Path`를 지정한다. CUDA 환경은 `.venv-cu128`로 바꾼다. 직접 설치한다면 새 가상환경에서 [공통 패키지](requirements-rl.txt)를 먼저 설치한 뒤 [CPU](requirements-rl-cpu.txt) 또는 [CUDA 12.8](requirements-rl-cu128.txt) 중 한 파일만 선택해 별도 `pip install -r` 명령으로 설치한다. PyTorch 전용 인덱스와 PyPI 설치를 분리한다.

[강화학습 알고리즘 개발 지침 · Q와 PPO 실습](RL_ALGORITHM_GUIDE.md) · [클래스와 학습기](DEVELOPMENT.md) · [프로젝트 작업 규칙](projects/AGENTS.md)

**ARGOS Lab**은 운용 앱과 별도로 실행하는 연구 도구다. Python 3.12 또는 3.13에서 아래 합성 실험은 증권사 계좌, 키, GPU, 네트워크 없이 실행할 수 있다. 다종목 연구에는 거래소 시간대 데이터가 필요하다. Windows에서는 `tzdata`를 설치한 환경을 사용한다.

## 연구실 시작

Windows 배포 폴더에서 **ArgosLab.exe**를 두 번 클릭한다. 브라우저의 실험 설계에서 기본 공유 Q와 합성 시세를 확인하고 학습 시작 → 결과 → 단건 추론을 누른다. 종료 버튼으로 로컬 서버를 닫는다. 탭만 닫으면 서버는 계속 실행된다. 소스판에서는 `python -B -m argos_research_lab ui`를 쓴다.

### 데이터셋 관리

**데이터셋 관리 → 새 창에서 열기**로 수집 화면을 따로 띄울 수 있다. 처음부터 이 화면을 열려면 `ArgosLab.exe ui --datasets`를 실행한다. 창은 같은 Lab 작업 공간과 트레이 세션을 공유한다. 창 하나만 닫을 때는 브라우저의 탭을 닫는다. 앱의 종료 버튼은 세션 전체를 종료한다.

1. **증권사 API**에서 키움 국내 모의, 키움 미국 모의, Alpaca Paper 중 하나를 선택한다. 종목은 쉼표로 구분한다. 국내는 1분·5분봉, 미국은 1분봉을 지원한다. 거래소 현지의 정규장만 대상으로 한다. 휴장일과 단축장은 따로 지정한다. 같은 공급자·거래소·봉 간격의 보관본을 선택하면 이미 갖고 있는 종목과 거래일을 대조한다.
2. **조회 예상량 확인 → 수집 범위 검토 → 이 범위로 한 번 수집** 순서로 진행한다. 예상 페이지는 최솟값이다. 인증은 Windows의 ARGOS 기본 프로필에 등록한 모의 키를 사용한다. 조회 동의는 5분간 한 번 유효하다. 조건을 바꾸거나 중단한 뒤 추가 요청하려면 다시 검토한다. 유료 구독 신청과 주문 기능은 없다.
3. **앱 종료까지**는 원본을 메모리에 둔다. 탭을 닫아도 트레이를 종료하기 전까지 다른 실험에 다시 쓸 수 있다. 해제하거나 종료한 뒤에는 해당 임시 원본을 복구할 수 없다. 학습 이력과 정책은 별도로 남는다. 재생이 필요하면 캐시 또는 영구 보관을 선택한다. 저장소 설정에서 한도와 캐시 보호를 관리한다.
4. **내 데이터셋**에서 종목을 누른 뒤 기간, 판단 주기, 보유 정책, 외부 입력 파일을 정하고 다시 검사한다. 기본 분할은 시간순이다. 날짜를 지정할 때는 학습 종료일과 검증 종료일을 함께 입력한다. 국내 장 마감 전 공백이 있는 경우 **국내 09:00~15:20**을 명시적으로 선택할 수 있다. 이 선택은 파생 일봉의 종가와 청산 시각에도 영향을 준다. 누락된 시세를 실제 체결로 간주하지 않는다.
5. **입력 편집**에서 주기별 OHLCV, 봉 수, 누락 처리, 계좌 항목을 바꾼다. **실험 설계**로 넘기면 선택한 프로젝트의 입력이 레시피에 반영된다. 화면의 편집 초안은 해당 데이터셋을 선택한 동안 유지된다. 다른 데이터셋으로 이동하기 전에 재사용할 조건은 레시피 세부 설정에서 복사해 둔다. 입력 호환성, 코드 승인, 학습 장치 여유는 각각 별도 검사한다.
6. **가상 자본과 비용**을 확인하고 학습을 시작한다. 국내 시세는 원, 미국 API 시세는 0.0001 USD 단위 정수로 기록한다. 예를 들어 미국 가상자본 10,000 USD는 `capital=100000000`이다. 기본 비용은 예제이며 증권사 요금으로 자동 변경되지 않는다. 두 시장은 따로 실험한다.

키 없이 확인하려면 **합성 시세**에서 여러 종목을 넣고 데이터셋을 만든다. **CSV**에서는 작업 공간의 `imports` 폴더에 둔 UTF-8 파일을 불러온다. Lab 표준 열은 아래 자료 설명을 따른다. ARGOS 국내 CSV는 `symbol,date,time,interval,open,high,low,close,volume` 순서다. KST 분봉 시작은 종료 시각으로 바꾸고, 일봉은 00:00 표기를 15:30으로 바꾼다. 분봉과 별도로 기록된 15:30 단일 종가 표시는 제외한 건수를 알려준다.

* 프로젝트 검사에서 예제 소스와 선언을 검토하고 해당 지문을 승인한다. 검사는 임시 작업 공간에서 짧은 학습, 재개, 복원과 재생을 대조한다. 별도 프로세스는 악성 코드 차단용 샌드박스가 아니다. 내용을 확인한 프로젝트만 승인한다.
* 합성 Q 예제는 프로젝트 검사 화면에서 실행한다. PPO는 종목이 하나여도 실험 설계 화면에서 실행한다. 새 프로젝트는 [개발 지침](DEVELOPMENT.md)과 [작업 규칙](projects/AGENTS.md)을 보고 폴더 하나를 추가한다. 배포본의 소스와 프로젝트 디렉터리도 함께 보관한다.
* 기본 연구 저장소는 사용자 홈의 `.argos-lab`이다. 기존 ARGOS 운용 설정과 연구 원본은 가져오거나 변경하지 않는다. 다른 경로는 `ArgosLab.exe --workspace D:\Research --projects D:\Projects ui`처럼 지정한다. 이전 버전의 실행 폴더를 보존하고 같은 저장소를 연다. 코드나 환경 지문이 달라진 기존 실험은 원래 버전에서 재생한다.
* 기본 공유 Q와 합성 Q는 포함된 Python으로 동작한다. 단일·다종목 PPO는 별도 학습 환경이 필요하다. `ArgosLab.exe device`로 확인한다. 기존 환경을 지정하려면 현재 셸의 `$env:ARGOS_LAB_PYTHON`에 학습용 python.exe 절대 경로를 넣고 같은 셸에서 시작한다.

## Windows 트레이와 백그라운드 학습

| 실행 방법 | 동작 |
|---|---|
| `ArgosLab.exe` | 브라우저를 열고 작업 표시줄 알림 영역에 Lab 아이콘을 추가한다. |
| `ArgosLab.exe --tray` | 처음에 브라우저를 열지 않고 알림 영역에서 시작한다. |
| `ArgosLab.exe --projects D:\Research\projects ui --tray` | 개발 폴더가 기본 프로젝트 목록을 대체한다. |
| `ArgosLab.exe ui --no-tray` | 브라우저와 콘솔만 사용한다. |
| `ArgosLab.exe ui --no-browser` | 트레이 없이 콘솔에 임시 로컬 주소를 출력한다. 주소는 공유하지 않는다. |

아이콘을 클릭하면 기존 연구실을 다시 연다. 같은 작업 공간에서 트레이 실행기를 다시 실행해도 기존 세션을 연다. 다른 프로젝트 경로를 적용하려면 기존 세션을 종료한 후 새 경로로 시작한다. 소스판은 `python -B -m argos_research_lab ui --tray`로 시작한다.

오른쪽 클릭 메뉴에서 지원하는 작업 상태를 확인한다. PPO 계열은 에폭 경계에서 저장하고 일괄 실험은 현재 항목을 마친 뒤 멈춘다. 학습 재개는 같은 세션에서 마지막으로 일시정지한 작업의 원래 설정으로 진행한다. 다른 학습을 시작하거나 앱을 완전히 종료한 경우에는 작업 이력과 원래 레시피로 재개한다. 공유 Q, 단일 종목 예제와 검사·평가 중에는 일시정지 메뉴가 없다.

작업 진행률 옆의 GPU 0 전체 사용률은 Windows 시스템 폴더의 nvidia-smi로 조회할 수 있을 때만 표시한다. 학습 최대 VRAM은 작업자가 보고한 할당량이다. 작업 중 종료하면 저장까지 기다리며 일괄 실험은 다음 항목을 시작하지 않는다. 브라우저 탭 닫기만으로 학습이 끝나지 않는다. PC 절전·종료나 로그아웃 중 계속 실행하는 서비스는 제공하지 않는다.

## PPO 실행과 고정 평가

Lab 폴더에서 예제의 선언과 코드를 먼저 읽고 아래를 실행한다. 승인 전에 목록의 지문과 대조한다. 다종목 정책은 `ppo`, `recurrent_ppo`, `staged_ppo` 예제를 제공한다. 예제의 회차와 비용은 동작 시험용이다.

```powershell
$lab = @("-B","-m","argos_research_lab")
$p = python @lab projects | ConvertFrom-Json | Where-Object id -eq "ppo"
python @lab trust ppo --digest $p.digest
python @lab check ppo
$file = "recipes/ppo.json"
$job = python @lab study --recipe $file | ConvertFrom-Json
python @lab evaluate $job.id --recipe $file --mode step --step 2
python @lab evaluate $job.id --recipe $file --mode score
python @lab evaluate $job.id --recipe $file --mode timing
$plan = python @lab batch plan --recipes $file --seeds 7 9 | ConvertFrom-Json
$plan.items
python @lab batch run --id $plan.id
python @lab batch compare --id $plan.id
```

* `sequential`은 순차 실행, `random_symbol`과 `random_window`는 종목 또는 연속 구간 선택이다. 에폭 경계에서 정지하려면 study에 `--pause-after 1`을 붙인다. 같은 레시피와 `--resume <id> --revision <revision>`으로 이어간다. 일괄 실행은 완료 건을 건너뛰고 실패한 항목은 명시적 retry만 허용한다.
* 기본 평가는 검증 구간이다. 새 시점은 훈련 뒤의 자료와 `--new-period`를 사용한다. `walk --help`에서 이동식·확장식 검증을 설정한다. `final`은 해당 작업 공간의 평가 구간을 **한 번만** 연다. 재현은 `reproduce --receipt <id>`로 기록한다. 다른 PC나 새 작업 공간의 열람 이력까지 추적하지 않는다.
* 추가 입력은 레시피에 `"features":"recipes/features.json"`을 넣는다. 화면에서는 imports 폴더에 복사하고 파일명만 넣는다. 예제는 생성·공개 시각이 기록된 2차원 합성 뉴스 벡터다. 실제 LLM 호출은 없다.
* CLI의 `feed query.json`은 예상 조회량만 계산한다. 상위 ARGOS 소스판에서는 `--responses pages.json --mode cache`로 저장된 응답을 대조할 수 있다. 외부 모의 수집은 데이터셋 관리의 1회 승인 경로에서 실행한다.

## Windows 실행본 만들기

ARGOS 본체는 상위 `build_windows.py`의 PyInstaller 단일 실행 파일이다. Lab은 C# 실행기, 독립 CPython, UI, 프로젝트 폴더를 함께 배포한다. 알고리즘 추가 시 재빌드할 필요가 없다. 모의 시세 연결을 포함하려면 상위 저장소와 하위 모듈을 준비하고 Lab 폴더에서 `python -I -B windows/build.py D:\Apps\ArgosLab-0.13 --quotes ..`를 실행한다. 이 옵션은 명시된 시세·키 접근 모듈만 복사한다. 키 값, 운용 DB, 주문 모듈은 복사하지 않는다. 옵션을 생략하면 로컬 실험용으로 빌드된다.

깨끗한 Windows x64용 표준 CPython 3.12 또는 3.13과 tzdata, .NET Framework 4의 csc.exe를 사용한다. 기존 설치와 다른 새 경로를 지정하고 배포할 때는 폴더 전체를 복사한다. 기본 학습 환경이 없고 다운로드가 필요할 때만 별도 Python으로 `python D:\Apps\ArgosLab-0.13\prepare.py D:\Apps\ArgosLab-0.13 --device cpu`를 사용한다. CUDA 12.8 환경은 `--device cu128`을 선택한다. 기존 환경은 덮어쓰지 않는다. 작업자 환경을 다른 위치에 두면 위의 환경 변수를 사용한다.

## 다종목 시뮬레이션

[기본 설정](recipes/shared-q.json)을 복사해서 종목과 시세 주기, 거래 조건을 바꿀 수 있다. [여러 주기 입력](recipes/multiscale.json)은 3종목의 1분·5분·1시간·일봉을 5분마다 모아 12개 시장 입력을 만든다. 판단 직전 계좌에서 현금과 보유량을 결합하면 14개가 된다. 기본 공유 Q는 기존 기준 전략의 상태 정의인 가격 방향과 보유 여부를 쓴다.

```powershell
$lab = @("-B", "-m", "argos_research_lab")
$file = "recipes/shared-q.json"
$check = python @lab preview --recipe $file | ConvertFrom-Json
$check.summary
$job = python @lab study --recipe $file --expected $check.fingerprint | ConvertFrom-Json
$job.detail.validation
$result = python @lab portfolio $job.id --recipe $file | ConvertFrom-Json
$result.shared_q.ledger
python @lab datasets
```

* `source.type`은 `synthetic`, `csv`, `saved` 중 선택한다. CSV는 UTF-8이며 `path`를 지정한다. 필수 열은 `symbol,ts,open,high,low,close,volume`이다. 시각은 봉 종료 UTC 초 또는 시차가 있는 ISO 시각이다. 금액은 정수 최소 단위다. `received,available,seq,candidate,market,exchange,interval,session`을 추가할 수 있다. 저장본은 `{"type":"saved","id":"…"}`로 선택한다.
* `source.mode`는 `temporary`(기본), `persistent`, `cache` 중 선택한다. 임시 실행은 원본을 복사해 저장하지 않는다. 자신의 CSV는 유지한다. 재현하려면 동일 원본을 다시 지정한다. 기본 한도는 30GB, 남길 공간은 5GB다. `limits --max-bytes 30000000000 --free-bytes 5000000000 --on-full oldest`로 조정한다. 다음 저장 때 오래된 시세 캐시부터 정리한다. `stop`을 선택하면 저장을 거절한다. `protect <id> on`으로 보호한 자료, 사용 중인 자료와 영구본은 정리에서 제외한다.
* `selection`에 시장·거래소·종목·시작일·종료일·세션·입력 주기·판단 간격을 설정한다. `train_end`와 `validation_end`는 거래소 현지 날짜다. 기본 달력은 평일 예시다. 실제 휴장과 단축장은 `calendar`에 날짜별로 `null` 또는 `["09:00","13:00"]`처럼 명시한다. 학습 시점까지 관측된 값으로만 정규화하고 검증에는 훈련 종료 시점의 계수를 쓴다. 미리보기는 훈련 입력만 보여 준다.
* 현금, 동일 후보 즉시 진입 보유, 고정 규칙, 공유 Q를 별도 계좌로 재생한다. 전체 보유는 참고용이다. 지연이 없는 봉 시뮬레이션에서 현재 봉 종료와 다음 봉 시작의 초가 같으면 다음 봉 시가부터 체결할 수 있다. 양의 지연은 주문 가능 시각을 지난 뒤에만 허용한다. 실제 호가 순서와 거래 가능량은 달라질 수 있다. 단타는 `account.session_mode`를 `intraday`, 이월은 `carry`로 설정한다. 수수료, 세금, 슬리피지는 실험 입력값이다. 예제 수치는 실제 증권사의 요율이 아니다.

## 받아오기

ARGOS Lab은 공개 저장소다. Lab만 개발하려면 아래 명령으로 시작한다. 합성 실험과 로컬 CSV는 Lab 단독으로 실행할 수 있다.

```powershell
git clone https://github.com/HUN9709/argos-lab.git
Set-Location argos-lab
.\setup.ps1
.\.venv\Scripts\python.exe -B -m argos_research_lab --help
```

상위 앱과 모의 시세 호스트까지 필요하면 `git clone --recurse-submodules https://github.com/HUN9709/ARGOS.git`으로 전체를 받고 `ARGOS/argos-lab`에서 Lab 환경을 준비한다. 기존 복제본은 작업 중인 변경을 먼저 보관하고 상위 저장소를 갱신한 뒤 `git submodule update --init --checkout -- argos-lab`으로 고정 버전을 가져온다.

서브모듈을 직접 수정할 때는 먼저 Lab 폴더에서 `git switch -c my-experiment`로 작업 브랜치를 만든다. 공개 저장소에 쓰기 권한이 없는 기여자는 포크에서 변경을 제안할 수 있다. 상위 버전은 Lab 변경을 먼저 반영하고 그 커밋으로 서브모듈을 갱신한다. 키, 계좌 정보, 실험 DB, 시세 원본과 모델 가중치는 커밋에서 제외한다.

## 합성 실험을 직접 실행하기

아래 PowerShell 예제는 새 임시 경로를 만들어 재실행 시 이전 시도와 섞이지 않는다. 일반 사용 시 `--workspace`를 생략하면 사용자 홈의 `.argos-lab`에 기록한다. 각 명령은 새 프로세스로 실행된다. 프로젝트 파일과 의존성을 직접 검토한 후 신뢰할 지문만 승인한다.

```powershell
$workspace = Join-Path $env:TEMP ("lab-" + [guid]::NewGuid().ToString("N"))
$lab = @("-B", "-m", "argos_research_lab", "--workspace", $workspace)
$basic = python @lab projects | ConvertFrom-Json | ForEach-Object { $_ } | Where-Object id -eq basic
Get-Content projects/basic/manifest.json, projects/basic/algorithm.py -Encoding UTF8
python @lab trust basic --digest $basic.digest
$a = python @lab register basic --seed 42 --epochs 20 --cost-bps 10 --budget 3 | ConvertFrom-Json
$paused = python @lab run $a.id --revision $a.revision --pause-after 7 | ConvertFrom-Json
python @lab resume $a.id --revision $paused.revision
python @lab infer $a.id --step 7
python @lab replay $a.id
python @lab history $a.id
```

**다른 보상만 추가하기**　[두 번째 프로젝트](examples/alternate/algorithm.py)는 손실일 때 벌점을 두 배로 바꾼다. 같은 PowerShell 세션에서 아래를 실행한다. 복제 예제가 기존 프로젝트를 덮어쓰지 않도록 확인한다.

```powershell
if (-not (Test-Path projects/alternate)) { Copy-Item examples/alternate -Destination projects/alternate -Recurse }
$alt = python @lab projects | ConvertFrom-Json | ForEach-Object { $_ } | Where-Object id -eq alternate
Get-Content projects/alternate/manifest.json, projects/alternate/algorithm.py -Encoding UTF8
python @lab trust alternate --digest $alt.digest
$b = python @lab register alternate | ConvertFrom-Json
python @lab run $b.id --revision $b.revision
python @lab compare $a.id $b.id
```

프로젝트는 `projects/<id>/manifest.json`과 `algorithm.py` 두 파일이 필수다. 추가 패키지는 선택 파일 `requirements.txt`에 명시하고 [별도로 승인](ENVIRONMENTS.md)한다. 샘플을 작업 폴더에 복사할 때는 `--projects`로 다른 경로를 지정할 수 있다. ID, 버전, 진입 클래스와 파일 바이트를 검사한다. 폴더 이름은 소문자 ID와 같아야 한다. 추가 파일, 심볼릭 링크, 중복 ID와 깨진 선언은 허용하지 않는다. 코드, 선언 또는 의존성을 바꾸면 다시 검토하고 새 실험을 등록한다. [기본 프로젝트](projects/basic/algorithm.py)와 [학습 엔진](argos_research_lab/learning.py)을 함께 참고한다.

## 동작과 복구

- [작업 관리자](argos_research_lab/runtime.py)가 준비와 대기를 한 트랜잭션으로 기록한다. 시드·비용·비교군·구간·원본·실행 환경과 두 코드 지문을 확정한다. 학습은 `run`으로 지정한 대기 작업만 시작한다. 모든 명령의 결과는 JSON이다. 실패 시 종료 코드는 0이 아니다.
- `list`, `show <id>`, `history <id>`에서 상태와 수정 번호를 확인한다. `pause <id> --revision N`과 `cancel <id> --revision N`은 다른 터미널에서 같은 작업 공간으로 요청한다. 학습기는 에폭 경계에서 멈춘다. 일시정지한 실행은 `resume <id> --revision N`으로 같은 ID와 시도를 이어간다. 재개 후 매 에폭의 난수열은 시드와 에폭 번호로 재구성한다.
- 취소·실패도 시도 예산을 소모한다. 예산은 같은 작업 공간 안에서 완전히 같은 등록 조건에 적용한다. 처리 중 강제 종료하면 다음 시작 때 잠금 소유자가 없는 작업을 실패로, 이미 취소 요청한 작업은 취소로 기록한다. 실패한 작업을 자동 재실행하지 않는다. 비정상 종료 시 남은 파일은 성공 기록과 지문이 없으면 정책으로 읽지 않는다.
- `registry.sqlite3`에는 등록과 순차 상태 변경을, `trusted/`에는 승인한 버전을, `artifacts/`에는 체크포인트와 정책 JSON을 저장한다. 정책은 실행 ID, 등록 조건과 파일 지문을 확인한 후 읽는다. Python 버전, 프로젝트, 코어가 달라지면 당시 환경에서 복원한다. 변경 감지는 손상 방지용이며 DB 전체를 바꿀 수 있는 관리자를 방어하지 않는다.
- 기존 앱의 학습 실험실과 CLI에서 내보낸 v2 JSON을 `reconcile 파일1.json 파일2.json`으로 대조할 수 있다. 파일당 최대 128 MiB다. 실행 ID와 지문만 `legacy/`에 남긴다. 기존 결과를 Lab의 성공 기록으로 변환하거나 모든 과거 시도를 인증하지 않는다. 기존 앱의 주문 및 운영 DB를 열 필요가 없다.
- 새 CLI와 변경된 상위 ARGOS의 기존 Q 실험 및 PPO 작업자는 같은 임시 폴더의 파일 잠금을 공유한다. Lab끼리는 작업 공간도 잠근다. 이전 설치본에는 이 잠금이 없으므로 동시에 실행하지 않는다. 학습·검증 작업자는 임시 폴더에서 격리 모드로 시작한다. 증권사 키·프로필을 넘기지 않으며 파일 쓰기, 소켓, 운영 파일 읽기 등을 제한한다. **Python 감사 훅은 OS 보안 경계가 아니다.** 출처를 신뢰하고 직접 검토한 프로젝트만 실행한다.

## 비교 기준과 시험

시드 42, 20회, 초기 현금 20,000, 편도 10bp를 기본으로 쓴다. 훈련 31판단과 시험 16판단의 구간은 겹치지 않는다. 종가를 관찰한 뒤 다음 시가에 체결하고 건별 비용은 올림한다. 남은 보유분은 마지막 종가로 평가한다. 보유군은 최초 체결 가능 시가에 동일 후보 1주를 매수한다. 초과 성과는 비용 차감 후 수익률 차이(%p)다.

| 합성 예제 | 정책 수익률 | 보유군 | 차이 | 체결 | 누적 비용 |
|---|---:|---:|---:|---:|---:|
| 기본 | 1.470% | 2.045% | -0.575%p | 7 | 76 |
| 손실 벌점 2배 | 0.040% | 2.045% | -2.005%p | 13 | 142 |

두 결과는 구현 재현용이다. 동일한 짧은 합성 구간으로 실전 수익성이나 우열을 추정할 수 없다.

```powershell
python -B -m unittest discover -s tests
# ARGOS에 서브모듈로 설치하고 상위 앱의 Python 환경을 준비했을 때
python -B -m unittest discover -s integration
```

[프로세스 통합 시험](tests/test_runtime.py)은 A 실행 후 B 폴더만 추가하고, 코어 지문·두 결과·단건 추론·기간 재생·비교 및 고장 복구를 대조한다. [상위 연동 시험](integration/test_argos.py)은 기존 저장본 다시 열기, 기존 CLI 재학습 대조, 잠금 경합과 해제를 확인한다. 시험에는 일회용 합성 자료만 쓴다. 가중치, 인증 정보, 결과 DB와 원본 시세를 Git에 올리지 않는다.
