# ARGOS Lab 알고리즘 개발과 인수 시험

**Lab 0.13.0** · [설치와 실행](README.md) · [Q·PPO 보상과 전처리](RL_ALGORITHM_GUIDE.md) · [단일 종목 일봉 PPO 인수 시험](#단일-종목-일봉-ppo-인수-시험)

목표는 **알고리즘 폴더 하나를 추가하고 기존 실행기로 학습·저장·복원·추론·비교까지 끝내는 것**이다. 소스판과 Windows 설치본은 같은 선언·소스 파일과 선택적 [requirements.txt](ENVIRONMENTS.md)를 읽는다. 추가 패키지가 있으면 코드 승인과 별도로 환경 관리에서 설치 계획을 승인해야 한다. [프로젝트별 작업 지침](projects/AGENTS.md)에는 AI나 동료에게 새 프로젝트를 맡길 때 필요한 최소 계약을 정리했다.

## 예제를 고르는 기준

| 디렉터리 | 바꾸는 부분 | 검증할 사항 |
|---|---|---|
| [basic](projects/basic/algorithm.py) | 6가지 상태와 2가지 목표 수량을 쓰는 기본 Q 표 | 정책을 수정하지 않은 비교 기준 |
| [trade_penalty](projects/trade_penalty/algorithm.py) | 체결 시 학습 보상에서 4bp 차감 | 체결 수가 달라져도 실제 가상 계좌 수수료율은 동일 |
| [linear_q](projects/linear_q/algorithm.py) | 6개 특징을 쓰는 선형 Q 함수 2개, 한 단계 TD 갱신 | 추론과 학습이 같은 특징 순서로 같은 계수를 참조 |
| [monte_carlo](projects/monte_carlo/algorithm.py) | 기존 Q 표를 에피소드 종료 후 매 방문 할인 수익으로 갱신 | 에폭 경계에서 중단·복원해도 동일한 정책, 지표와 판단 |
| [ppo](projects/ppo/algorithm.py) · [recurrent_ppo](projects/recurrent_ppo/algorithm.py) | 다종목 정책의 순환 메모리 사용 여부 | 동일 후보·계좌·기간으로 재생하고 종목별 메모리 대조 |
| [staged_ppo](projects/staged_ppo/algorithm.py) | 인코더 사전학습, 인코더 고정, 전체 미세 조정 | 단계별 갱신 대상과 옵티마이저 복원 |

## 새 schema 1 프로젝트 만들기

Lab 루트 디렉터리에서 시작한다. 사용자가 지정한 기존 프로젝트 경로가 있으면 그 경로를 사용한다. 새 프로젝트는 예시로 my_policy라고 부른다. 이미 존재하는 ID를 덮어쓰지 않는다.

~~~text
projects/
  AGENTS.md
  basic/
    manifest.json
    algorithm.py
  my_policy/
    manifest.json
    algorithm.py
~~~

manifest.json은 다음 네 필드만 갖는다. ID와 실제 폴더 이름은 일치해야 한다. 버전은 각 부분에 불필요한 선행 0이 없는 세 정수다. 파일은 UTF-8 BOM 없이 저장한다. 선언 파일은 16KiB, Python 소스는 1MiB까지 허용한다.

~~~json
{
  "schema": 1,
  "id": "my_policy",
  "version": "1.0.0",
  "entry": "algorithm:Algorithm"
}
~~~

algorithm.py의 시작 예제다. 보유한 상태로 다음 봉을 맞는 경우에만 훈련 보상에서 1bp를 차감한다. 실제 정책의 유용성을 보장하는 규칙은 아니다.

~~~python
from argos_research_lab.learning import RLAlgorithmBase


class Algorithm(RLAlgorithmBase):
    def Reward(self, transition):
        net_bps = super().Reward(transition)
        return net_bps - float(transition.after.held)
~~~

프로젝트 폴더는 탐색 때마다 검증한다. ID 중복, 경로 이탈, 링크, 추가 파일, 깨진 선언은 전체 목록의 오류다. 프로젝트 최상위의 일반 파일 AGENTS.md만 예외다. 이 파일은 작업자에 전달하지 않는다. 프로젝트 내부에 __init__.py나 README, __pycache__를 추가하지 않는다. 실행 결과는 작업 공간에 둔다.

## 계약과 교체 범위

### schema 1 합성 Q의 정책과 모델

[learning.py](argos_research_lab/learning.py)의 RLAlgorithmBase를 상속한다. 생성자는 인자를 받지 않는다. 클래스와 보조 함수는 algorithm.py 한 파일에 넣는다. schema 1은 표준 라이브러리와 argos_research_lab.learning의 공개 항목을 사용한다.

| 항목 | 계약 |
|---|---|
| GetInputSpec() | symbol, step, open, close, cash, held 순서. 기본 합성 환경의 고정 규격 |
| GetActionSpec() | 정수 튜플 (0, 1). 수량은 거래 증감량과 구별되는 체결 후 목표 보유량 |
| Execute(observation, memory) | PolicyOutput((score0, score1), next_memory). 유한한 두 점수, 0 이상 2의 53승 미만 정수 메모리. 첫 호출에는 None 입력 |
| Reward(transition) | 유한한 숫자. before, after, target, fee, status, net_change로 계산. 기본값은 net_change × 10,000 ÷ 20,000 |
| CreateTrainer() | self를 전달해 생성한 TrainerBase 파생 인스턴스 |
| Learn(ctx) | 기본 구현은 CreateTrainer().Train(ctx)를 호출 |

기본 Q 표의 인덱스는 state_offset(observation, memory) + action이다. 방향은 직전 종가 대비 하락·동일·상승으로 구분하고 첫 봉은 동일로 간주한다. 기본 모델의 다음 메모리는 observation.close다. 기본 학습기와 인덱스가 맞지 않는 새 모델에는 전용 학습기를 연결한다.

동결 추론에서는 높은 점수의 목표를 선택하고 동점이면 현재 보유량을 유지한다. 미보유에서 0은 WAIT, 1은 BUY다. 보유에서 0은 SELL, 1은 HOLD다. 훈련 시 탐색은 DecisionRunner가 담당한다. Execute에서 계좌나 가중치를 바꾸거나 자체 주문을 내지 않는다.

### schema 1의 학습기를 직접 구현하는 경우

1. TrainerBase의 초기 self.q는 12개 계수다. 원래 가중치를 복사하고 ctx.resume이 있으면 RestoreState(ctx)를 호출한다. 중단 전의 초기값과 최종 결과를 비교할 수 있도록 초기 복사는 복원보다 앞에 둔다.
2. 각 에폭에서 SyntheticMarket(ctx.bars, ctx.cost_bps)를 새로 만들고 이전 메모리를 None으로 초기화한다. 시드는 예제처럼 (epoch << 31) | ctx.seed로 복원할 수 있다. 추가 난수원이나 옵티마이저가 있으면 상태도 저장·검사한다.
3. 현재 market.obs로 DecisionRunner(model.Execute).decide(obs, memory, rng)를 호출한다. 반환된 target 한 개를 튜플로 묶어 market.Step((target,))에 넘긴다. 다음 시가에서 체결되고 종가로 평가된다. 미래 봉이나 평가용 자료를 미리 읽지 않는다.
4. 모델이 갱신되면 self.q와 self.algorithm.weights를 일치시킨다. 추론용 weights는 항상 유한한 길이 12의 수치열이다. 수익률과 비용은 공통 원장으로 계산하므로 별도의 보상을 수익으로 기록하지 않는다.
5. 에폭을 마친 뒤 self.done을 증가시키고 ctx.checkpoint_callback이 있으면 self.SaveState(ctx)를 넘긴다. 이어서 ctx.progress(self.done, ctx.epochs)를 정확히 한 번 호출한다. 제어기가 이 경계에서 중지·취소를 처리하므로 중단 신호를 잡아 무시하지 않는다.
6. 반환 객체에 initial_weights, weights, metrics를 포함한다. metrics에는 적어도 정수 epochs, steps, changed_weights를 넣는다. 준비된 예제는 mean_episode_reward와 실제 갱신 방식에 맞는 평균 제곱 오차도 기록한다.

schema 1은 12개 계수의 합성 시험용 저장 형식이다. 임의 크기 네트워크를 이 형식에 저장할 수 없다. 다종목 학습용 schema 2의 현재 모델 범위는 아래에 정리했다.

## 새 프로세스에서 인수 시험하기

PowerShell에서 아래 블록을 순서대로 실행한다. 새 프로젝트 이름이 다르면 my_policy만 해당 ID로 바꾼다. 프로젝트 두 개를 담은 외부 디렉터리도 --projects로 선택할 수 있다. 작업 공간에는 이력과 신뢰 기록, 저장된 정책이 남는다. 다음 실행에서 재사용할 때 같은 경로를 지정한다.

~~~powershell
$workspace = Join-Path $env:TEMP ("argos-lab-check-" + [guid]::NewGuid().ToString("N"))
$catalog = (Resolve-Path ./projects).Path
$ids = @("basic", "my_policy")
$exe = "python"
$lab = @("-B", "-m", "argos_research_lab", "--workspace", $workspace, "--projects", $catalog)
~~~

Windows 설치본은 설치 폴더에서 앞의 두 실행기 변수만 다음처럼 바꾼다. 설치본과 소스판을 모두 시험할 때에는 각 실행기에 새 작업 공간을 쓰고 동일한 프로젝트 디렉터리를 지정한다. 소스 코드, 기존 설치본과 패키지 목록을 수정할 필요가 없다.

~~~powershell
$exe = (Resolve-Path ./ArgosLab.exe).Path
$lab = @("--workspace", $workspace, "--projects", $catalog)
~~~

먼저 파일과 지문을 확인한다. 직접 검토한 두 프로젝트만 다음 승인 단계로 넘긴다. 프로젝트 탐색은 플러그인을 실행하지 않는다. 신뢰 기록은 파일의 실제 바이트에 묶이므로 줄바꿈만 바뀌어도 다시 검토해야 한다.

~~~powershell
$listed = & $exe @lab projects | ConvertFrom-Json
foreach ($name in $ids) {
    $dir = Join-Path $catalog $name
    Get-Content -LiteralPath (Join-Path $dir "manifest.json") -Encoding UTF8
    Get-Content -LiteralPath (Join-Path $dir "algorithm.py") -Encoding UTF8
    $listed | Where-Object id -eq $name
}
~~~

이후 각 명령은 새로운 프로세스에서 실행된다. check는 격리한 임시 작업 공간에서 2에폭의 단기 학습, 첫 에폭 중지·복원, 연속 학습 대조와 단건·기간 재생을 검사한다. 실제 연구 이력의 시도 횟수에 포함되지 않는다. 검사 통과 후 동일한 조건으로 새 실험을 등록한다.

~~~powershell
$runs = @()
foreach ($name in $ids) {
    $info = $listed | Where-Object id -eq $name
    if (-not $info.digest) { throw "프로젝트 목록을 확인하세요." }
    & $exe @lab trust $name --digest $info.digest
    if ($LASTEXITCODE -ne 0) { throw "신뢰 기록 실패" }
    $check = & $exe @lab check $name | ConvertFrom-Json
    if (-not $check.ok) { throw "프로젝트 검사 실패" }
    $job = & $exe @lab register $name --seed 42 --epochs 20 --cost-bps 10 --budget 3 | ConvertFrom-Json
    if (-not $job.id) { throw "실험 등록 실패" }
    $done = & $exe @lab run $job.id --revision $job.revision | ConvertFrom-Json
    if ($done.status -ne "succeeded") { throw "훈련 미완료" }
    $saved = & $exe @lab show $job.id | ConvertFrom-Json
    if ($saved.detail.metrics.changed_weights -le 0) { throw "가중치가 갱신되지 않았습니다." }
    $single = & $exe @lab infer $job.id --step 7 | ConvertFrom-Json
    $period = & $exe @lab replay $job.id | ConvertFrom-Json
    if ($period.decisions.Count -ne 16) { throw "재생 시점 누락" }
    $left = ConvertTo-Json -InputObject $single -Depth 10 -Compress
    $right = ConvertTo-Json -InputObject $period.decisions[7] -Depth 10 -Compress
    if ($left -ne $right) { throw "단건 판단이 재생 결과와 다릅니다." }
    $runs += $job.id
}
$comparison = & $exe @lab compare @runs | ConvertFrom-Json
if ($comparison.results.Count -ne 2) { throw "비교 결과를 확인하세요." }
$comparison.results | Format-Table id, project, excess_pct
~~~

스텝 번호는 0부터 시작한다. 기본 예제는 20에폭에서 총 620회 훈련 전이를 처리하고 16개 시점의 평가 판단을 남긴다. 비교 조건 중 프로젝트 외 항목이 다르면 compare가 거부한다. 합성 구간의 손익은 계산과 재현을 점검하는 용도다.

## 단일 종목 일봉 PPO 인수 시험

종목 수가 하나여도 PPO는 `schema=2`와 `engine=torch`를 사용한다. 기본 제공 `ppo` 프로젝트의 입력만 레시피에서 바꾼다. [프로젝트 등록](RL_ALGORITHM_GUIDE.md#프로젝트-등록과-데이터셋-연결) 후 다른 정책을 시험할 때는 프로젝트 ID와 입력 규격을 함께 바꾼다.

**준비**　PowerShell 7에서 Lab 루트로 이동한다. [설치 안내](README.md#소스-개발용-python-환경)에 따라 기본 환경과 CPU 학습 환경을 준비한다. 새 복제본에서 각각 `.\setup.ps1`, `.\setup.ps1 -Profile cpu`를 한 번 실행한다. 기존 환경을 재사용하려면 아래 두 Python 경로를 해당 환경에 맞춘다. 예제에는 증권사 키나 실제 종목 데이터가 필요 없다.

~~~powershell
$exe = (Resolve-Path .\.venv\Scripts\python.exe).Path
$env:ARGOS_LAB_PYTHON = (Resolve-Path .\.venv-cpu\Scripts\python.exe).Path
$workspace = Join-Path $env:TEMP ("argos-daily-" + [guid]::NewGuid().ToString("N"))
New-Item -ItemType Directory -Path $workspace | Out-Null
$lab = @("-B", "-m", "argos_research_lab", "--workspace", $workspace)
$recipe = Join-Path $workspace "daily.json"
$id = "ppo"
& $exe @lab device
$p = (& $exe @lab projects | ConvertFrom-Json) | Where-Object id -eq $id
if (-not $p.digest) { throw "프로젝트 ID를 확인하세요." }
Get-Content "./projects/$id/manifest.json", "./projects/$id/algorithm.py" -Encoding UTF8
if (Test-Path "./projects/$id/requirements.txt") { Get-Content "./projects/$id/requirements.txt" }
~~~

**입력 확인**　코드를 검토한 다음 선택한 버전만 승인한다. 별도 패키지가 필요한 프로젝트라면 [설치 계획 검토와 설치](ENVIRONMENTS.md)도 같은 작업 공간에서 진행한다. 합성 일봉 400개 중 직전 60봉의 OHLCV를 순서대로 펼치고 보유 여부를 추가한다. 이 레시피의 시세 입력은 Z-score를 적용한 300개 값이다. 보유 여부를 더한 모델 입력은 301차원이다.

~~~powershell
& $exe @lab trust $id --digest $p.digest
if ($LASTEXITCODE -ne 0) { throw "프로젝트 승인 실패" }
@{
    project = $id
    source = @{ type = "synthetic"; symbols = @("AAA"); interval = "1d"; days = 400 }
    selection = @{ source = "1d"; decision = "1d" }
    inputs = @{
        schema = 1
        account = @("held")
        inputs = @(@{
            interval = "1d"; fields = @("open","high","low","close","volume")
            length = 60; dimension = 300
        })
    }
    account = @{ session_mode = "carry"; lot = 1 }
    training = @{ seed = 42; epochs = 2; width = 32; device = "cpu" }
} | ConvertTo-Json -Depth 8 | Set-Content -LiteralPath $recipe -Encoding utf8
$preview = & $exe @lab preview --recipe $recipe | ConvertFrom-Json
if (-not $preview.fingerprint) { throw "레시피 미리보기 실패" }
$preview.summary.counts
~~~

**학습과 동결 재생**　미리보기에서 시점 수와 거래 조건을 확인한 뒤 같은 지문으로 학습한다. 다음 명령은 매번 새 프로세스에서 정책을 읽는다. 검증 구간의 8번째 판단과 단건 추론을 대조하며 최종 평가 구간은 열지 않는다.

~~~powershell
$job = & $exe @lab study --recipe $recipe --expected $preview.fingerprint | ConvertFrom-Json
if ($job.status -ne "succeeded") { throw "학습 미완료" }
$score = & $exe @lab evaluate $job.id --recipe $recipe --mode score | ConvertFrom-Json
$step = & $exe @lab evaluate $job.id --recipe $recipe --mode step --step 7 | ConvertFrom-Json
if (-not $step.decision -or $score.refits -ne 0 -or $score.training_steps -ne 0) {
    throw "동결 추론 확인 실패"
}
foreach ($key in @("ts","actions","account")) {
    $a = ConvertTo-Json -InputObject $score.policy.decisions[7].$key -Depth 20 -Compress
    $b = ConvertTo-Json -InputObject $step.decision.$key -Depth 20 -Compress
    if ($a -ne $b) { throw "단건과 기간 판단 불일치 ($key)" }
}
$score.policy.decisions.Count
$score.metrics | Format-List return_pct, baseline_pct, excess_pct, max_drawdown_pct, exposure_pct
~~~

기본 예제의 학습·검증·평가 시점 수는 각각 **204·67·68**이다. 검증 구간 마지막 봉은 직전 판단의 결과를 계산하므로 실제 판단은 **66회**다. 이 수치는 구현을 검증하는 기준이다. 수익성이나 적정 보유 일수는 실제 시세와 독립 평가로 검토한다.

### 실제 일봉으로 바꾸기 전 확인할 사항

- [데이터셋 관리](README.md#데이터셋-관리)에서 일봉 CSV를 가져오고 시장·종목·거래일 달력과 구간을 지정한다. 기본 달력은 평일을 사용하므로 실제 휴장일과 단축장을 반영한다. 일봉 변환과 분할·배당 처리가 일관적인지 확인한다.
- `carry`는 익일 보유를 허용한다. 다음 봉부터 체결을 시도하며 시가 체결 한도 계산에 해당 봉의 전체 거래량이 들어갈 수 있다. 당일 거래량을 미리 알 수 없는 시가 주문의 실행 가능성을 이 결과만으로 판단하지 않는다.
- `score`는 검증 구간의 전체 전략을 재생한다. 별도 `timing` 진단은 `carry`에서 종목별 최초 진입 한 번과 기본 3봉 청산을 비교한다. 20·40·60거래일 재진입 전략의 전체 성과로 해석하지 않는다. `final`은 최종 구간을 소모하므로 조건을 확정한 뒤에만 사용한다.

## 다종목 PPO와 화면

[PPO 선언](projects/ppo/manifest.json)과 [레시피](recipes/ppo.json)를 함께 확인한다. schema 2, engine torch를 선택한다. 입력 선언의 schema는 1이다. 입력 주기, 필드 순서, 관찰 길이, 필수 여부, 결측 규칙과 차원은 실제 정의에 맞춰야 한다. 각 그룹의 dimension은 관찰 길이와 필드 개수의 곱이다. 필수 입력은 누락 시 중지한다. 선택 입력에는 zero 또는 carry와 결측 마스크를 사용한다.

PPOAlgorithm을 상속하고 recurrent와 trainer를 지정한다. [학습 구현](argos_research_lab/tensor.py)은 ActorCritic의 순방향 또는 LSTM 변형을 생성한다. PPO의 Execute는 텐서와 순환 메모리를 받아 정책 로짓·가치 추정치와 다음 메모리를 반환한다. schema 1의 PolicyOutput과 계약이 다르다. 현재 동결 추론은 공통 ActorCritic의 액터 가중치 형식을 사용하므로 임의 신경망 구조를 자동 복원하지 않는다.

새 PPO를 시험하려면 프로젝트 ID를 맞춘 별도 레시피를 프로젝트 **밖**에 둔다. 아래는 번들 ppo 예제다. 먼저 device와 프로젝트 파일과 의존성을 확인하고 신뢰한 프로젝트만 승인한다. check의 레시피는 외부 특징·CSV가 없는 CPU 합성 실험이어야 한다.

~~~powershell
& $exe @lab device
$p = $listed | Where-Object id -eq "ppo"
Get-Content ./projects/ppo/manifest.json, ./projects/ppo/algorithm.py -Encoding UTF8
& $exe @lab trust ppo --digest $p.digest
& $exe @lab check ppo --recipe ./recipes/ppo.json
$preview = & $exe @lab preview --recipe ./recipes/ppo.json | ConvertFrom-Json
$study = & $exe @lab study --recipe ./recipes/ppo.json --expected $preview.fingerprint | ConvertFrom-Json
& $exe @lab evaluate $study.id --recipe ./recipes/ppo.json --mode score
~~~

ui 명령 또는 Windows 실행 파일로 연구 화면을 연다. 프로젝트를 추가한 뒤 목록을 다시 불러온다. 알고리즘 이름을 화면 코드에 등록하거나 설치본을 다시 빌드하지 않는다. 재생은 저장 당시의 정책과 전처리를 사용한다. 연습에는 검증 구간인 score를 쓰며 최종 구간 열람은 별도 이력으로 남는다.

## 문제를 찾는 순서

| 증상 | 확인할 내용 |
|---|---|
| 목록 조회 실패 | 폴더명과 ID, 기본 두 파일과 선택적 requirements.txt, JSON 문자 인코딩, 링크·캐시 여부 |
| 승인 또는 check 실패 | 현재 작업 공간의 신뢰 지문, 파일 변경 여부와 환경 설치 상태, 클래스 상속과 입력 규격 |
| 체크포인트 재개 불일치 | 에폭·가중치·누적 통계·난수 상태, 저장 콜백과 진행 보고 순서 |
| 재시작 후 판단 변경 | 인스턴스 안에만 남은 상태, 훈련과 추론의 특징 순서, 메모리 초기화, 추론 중 가중치 변경 |
| 비교 거절 | 동일 실행기와 작업 공간, 시드·에폭·비용·구간·환경 고정 여부 |

소스판에서는 python -B -m unittest discover -s tests -p test_examples.py로 기본 프로젝트와 세 예제의 실제 프로세스 경계를 확인할 수 있다. 주문, 증권사 키, 운영 데이터베이스가 필요하지 않다. 실행 파일과 저장된 정책 취급은 [README](README.md)를 참고한다.
