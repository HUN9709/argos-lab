# ARGOS Lab

**LAB-01과 LAB-02를 구현한 독립 연구용 CLI**다. Python 3.12 또는 3.13 표준 라이브러리만 쓴다. 모의 계좌, 키, GPU, 네트워크가 없어도 실행할 수 있다. 현재 지원 범위는 합성 종목 하나, 목표 0주 또는 1주, 작은 Q 학습기다. 실자료·PPO·운용 배포·GUI는 후속 단계다.

## 받아오기

개인 GitHub 계정에 이 비공개 저장소를 읽을 권한이 있어야 한다. 상위 ARGOS 폴더에서 아래 명령으로 고정 버전을 선택한다. 기본 `--recurse-submodules`는 기존 여섯 모듈만 받는다.

```powershell
git submodule update --init --checkout -- argos-lab
Set-Location argos-lab
python -B -m argos_research_lab --help
```

독립 개발도 가능하다. `git clone https://github.com/HUN9709/argos-lab.git`을 사용한다. 상위에서 고정된 서브모듈을 직접 수정할 때는 먼저 `git switch -c my-experiment`로 브랜치를 만든다. Lab 커밋을 먼저 올리고 상위에서 참조를 갱신한다.

## 합성 실험을 직접 실행하기

아래 PowerShell 예제는 새 임시 경로를 만들어 재실행 시 이전 시도와 섞이지 않는다. 일반 사용 시 `--workspace`를 생략하면 사용자 홈의 `.argos-lab`에 기록한다. 각 명령은 새 프로세스로 실행된다. 프로젝트의 두 파일을 직접 검토한 후 신뢰할 지문만 승인한다.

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

프로젝트는 `projects/<id>/manifest.json`과 `algorithm.py` 두 파일로 구성한다. 샘플을 작업 폴더에 복사할 때는 `--projects`로 다른 경로를 지정할 수 있다. ID, 버전, 진입 클래스와 파일 바이트를 검사한다. 폴더 이름은 소문자 ID와 같아야 한다. 추가 파일, 심볼릭 링크, 중복 ID와 깨진 선언은 허용하지 않는다. 코드 또는 선언을 바꾸면 다시 검토하고 새 실험을 등록한다. [기본 프로젝트](projects/basic/algorithm.py)와 [학습 엔진](argos_research_lab/learning.py)을 함께 참고한다.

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
