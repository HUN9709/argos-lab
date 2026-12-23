# ARGOS Lab 강화학습 알고리즘 개발 지침

**ARGOS Lab 0.13에서 새 알고리즘을 등록하고 학습·복원·재생하는 방법을 다룬다.** 아래 실습에서는 체결 규칙을 고정하고 보유 중 손실에 주는 벌점만 바꾼다. 합성 시세로 구현을 검증한다.

[설치와 실행](README.md) · [의존성 설치와 복구](ENVIRONMENTS.md) · [클래스 계약과 학습기 예제](DEVELOPMENT.md) · [AI 작업 규칙](projects/AGENTS.md)

## 1. 실험을 고른다

### 프로젝트 등록과 데이터셋 연결

1. 소스판은 Lab의 `projects`, 배포판은 `ArgosLab.exe` 옆의 `projects` 아래에 폴더를 한 개 만든다. 예를 들어 `projects/my_ppo`에 [PPO 선언](projects/ppo/manifest.json)과 [구현](projects/ppo/algorithm.py)을 복사하고 선언의 `id`를 `my_ppo`로 바꾼다. `entry`는 `algorithm:Algorithm`이다. 별도 개발 폴더를 사용하려면 `ArgosLab.exe --projects D:\Research\projects ui`로 실행한다.
2. **프로젝트 검사 → 목록 갱신 → 코드 검토 → 이 버전 승인 → 검사 실행** 순서로 확인한다. 폴더 이름과 ID가 같아야 하며 추가 패키지가 있으면 코드 승인 후 [환경 관리](ENVIRONMENTS.md)에서 버전과 설치 출처를 검토하고 설치한다. 승인 후 선언·코드·의존성이 바뀌면 다시 검토한다.
3. 실제 시장 원본을 쓰는 프로젝트는 `schema=2`, `engine=torch`로 선언한다. 입력 차원이 바뀌어도 동작하는 구현에서만 `options.editable_inputs`를 `true`로 둔다. 이 설정이 없으면 기본 규격으로 고정한다. 제공 PPO 3종은 0.12에서 이 옵션을 추가했으므로 처음 한 번 새 지문을 승인한다.
4. **데이터셋 관리 → 입력 편집 → 규격 적용 → 실험 설계**에서 유효한 조합을 시험한다. 시세는 1~16개 그룹에 최소 한 개 필수 그룹을 둔다. 그룹의 차원은 봉 수 × 선택한 시세 항목 수다. 외부 입력을 포함한 시세 합계는 최대 512개다. 계좌 항목은 별도이며 PPO에서 마지막은 `held`다. 원본과 프로젝트 파일을 유지한 채 레시피, 전처리, 정책에서 실제 입력 순서를 대조한다.
5. `schema=1` 단일 종목 예제는 합성 전용이며 공유 Q의 상태는 가격 방향과 보유 여부로 고정한다. 다종목 실험에서는 같은 원본을 선택해도 입력별로 예열에 필요한 기간이 달라질 수 있다. 알고리즘 간 비교 전에 실제 판단 기간과 비용 설정을 확인한다.

| 항목 | 단일 종목 합성 Q | 단일·다종목 PPO |
|---|---|---|
| 선언과 예제 | schema 1, [basic](projects/basic/algorithm.py) | schema 2, engine torch, [ppo](projects/ppo/manifest.json) |
| 기본 보상 | 순자산 변화 × 10,000 ÷ 초기 자본, bp | 종목별 순손익 기여 × 100 ÷ 초기 자본, % 단위 |
| 실제 체결 후 수량 | `transition.after.held` | `transition.next_held` |
| 고정 추론에서 점수가 같을 때 | 현재 보유량 유지 | 0 선택 |
| 학습·검증 | `register → run → infer → replay → compare` | `preview → study → evaluate` |

미체결이나 부분 체결이 있으면 목표와 보유 수량이 다를 수 있다. PPO의 `target`은 0·1 중 선택한 행동이다. 실제 보유량으로 벌점을 계산한다. 두 기본 보상 모두 거래 비용이 이미 반영돼 있다. 수수료를 보상에서 다시 빼면 의미가 달라진다.

### PPO에서 전처리와 판단을 구분하기

| 순서 | 0.13의 실제 처리 |
|---|---|
| 1. 원본 선택 | 선언 또는 레시피의 `inputs`가 봉 주기·항목·길이를 정한다. [데이터셋](argos_research_lab/dataset.py)은 그룹 선언 순서대로, 그룹 안에서 오래된 봉부터 각 봉의 필드 순서로 펼쳐 `frame["raw"]`에 담는다. |
| 2. 표준화 | 학습 중에는 그 시점까지 관측한 훈련 후보들의 차원별 누적 평균과 표준편차로 Z-score를 계산한다. 검증·평가에는 훈련 종료 시점에 저장한 통계만 쓴다. [외부 특징](argos_research_lab/features.py)도 별도 통계로 표준화한다. |
| 3. 계좌 결합 | [PPO 작업자](argos_research_lab/tensor.py)는 `frame["inputs"]`의 표준화된 벡터 뒤에 선택한 계좌 금액을 초기 자본으로 나눈 값과 보유 여부 0·1을 붙인다. |
| 4. 정책 실행 | `Execute(observation, memory)`는 결합된 텐서와 직전 메모리를 받는다. 학습 경험 수집, 손실 계산, Lab의 고정 추론에서 같은 연산을 재현해야 한다. |

**Z-score도 전처리다.** 현재 레시피에는 표준화를 끄는 옵션이 없다. 전일 종가 100원과 오늘 종가 105원의 변화율 5%를 구하려면 표준화 전 가격 두 개가 필요하다. `Execute()`에 들어온 값을 서로 나누면 그 변화율을 얻을 수 없다. 사용자 정의 `PPOTrainer.Train(ctx)`에서 `ctx.frames`의 원본을 볼 수 있지만 고정 추론은 학습기를 호출하지 않는다. 학습기에만 변환을 추가하면 재생과 입력이 달라진다.

`Preprocess()`, `BuildState()`, `CreatePreprocessor()`는 **설계 후보**다. 프로젝트에 같은 이름의 함수를 정의해도 0.13이 자동 호출하지 않는다. 원본 입력이나 선택적 표준화가 필요하다면 학습·단건 추론·기간 재생에 동일하게 적용할 전처리 방식과 저장·복원 규격을 먼저 정의해야 한다. 체결과 평가에 쓸 원본 가격 열을 수익률로 덮어쓰지 않는다.

이미 표준화된 입력만으로 수행할 연산은 프로젝트의 `Execute()`에 구현할 수 있다. 예를 들어 아래 코드는 시세·외부 특징의 범위를 제한하고 계좌 값은 유지한다. 2~4절의 보상 실습과 별개로 비교한다.

~~~python
import torch
from argos_research_lab.tensor import PPOAlgorithm

class Algorithm(PPOAlgorithm):
    def Execute(self, observation, memory):
        n = sum(k != "held" for k in self.input_spec.get("account", [])) + 1
        market = observation[..., :-n].clamp(-5.0, 5.0)
        x = torch.cat((market, observation[..., -n:]), dim=-1)
        return super().Execute(x, memory)
~~~

이 변환을 시험할 때는 새 프로젝트의 `algorithm.py`에 예제를 넣고 [일봉 인수 시험](DEVELOPMENT.md#단일-종목-일봉-ppo-인수-시험)의 `$id`를 새 ID로 바꾼다. OHLCV 60거래일 × 5개 항목과 보유 여부를 합친 입력은 301차원이다. 120봉 × 5개 항목은 600차원으로 현재 512차원 제한을 넘는다.

`Execute()`의 시간축 `T`는 호출 방식에 따라 달라진다. 판단 시에는 `T=1`이고 학습 갱신 시에는 여러 판단이 배치로 들어온다. 60일분 시세는 매 판단의 특징축 `F`에 들어 있다. 따라서 배치의 직전 행을 어제 봉으로 가정하거나 뒤쪽 행을 참조하면 안 된다. 변환을 추가했으면 Lab 단건 판단과 기간 재생을 대조한다. 상위 ARGOS 대조기는 프로젝트의 임의 코드를 실행하지 않으므로 이 예제처럼 `Execute()`를 바꾼 정책이 그대로 호환된다고 가정하지 않는다.

관찰 길이 60봉은 매도 기한을 뜻하지 않는다. `carry`는 익일 보유를 허용한다. 이 모드에서 `selection.horizon`은 결과가 다음 구간을 침범하지 않도록 학습·검증 구간의 끝에서 제외할 봉 수를 정한다.

## 2. 임시 프로젝트 두 개 만들기

프로젝트마다 `manifest.json`과 `algorithm.py` 두 파일이 필수다. 추가 패키지가 필요한 프로젝트에만 `requirements.txt`를 둔다. 실습에서는 검증된 선언 파일을 복사한 뒤 ID를 바꾼다. 레시피는 프로젝트 폴더 밖에 두므로 코드를 바꾸지 않고도 시드나 데이터, 학습 조건을 비교할 수 있다.

| 변경하려는 동작 | 구현 위치 | 확인할 항목 |
|---|---|---|
| 보유 중 손실에 추가 벌점 | `Algorithm.Reward` | 체결 여부와 보유 수량을 보며 원장과 기준군은 그대로 둔다. |
| 한 시점의 판단 | `Algorithm.Execute` | 입력으로 들어온 관측과 직전 메모리만 사용하고, 점수와 다음 메모리를 반환한다. |
| 갱신 주기·학습 단계 | 학습기의 `Train` 또는 프로젝트가 지정한 학습 단계 | 체크포인트 규격을 지키고 재개 후 첫 갱신을 연속 학습과 비교한다. |
| 후보군·기간·비용·시드 | 레시피 및 실행 명령 | 같은 정책의 성과를 비교할 때 함께 바뀐 조건을 기록한다. |

PowerShell에서 Lab 저장소 루트 또는 ArgosLab.exe가 있는 폴더로 이동한다. 아래 블록은 **같은 셸에서 위부터** 실행한다. 소스판에서는 Python 3.12 또는 3.13을 활성화한다. `python` 명령이 Windows의 설치 바로 가기를 가리키면 아래 `$exe`에 실제 python.exe 절대 경로를 쓴다. Windows 소스판의 다종목 실험에는 tzdata가 필요하다.

Q는 Python 표준 라이브러리로 동작한다. PPO에는 별도 PyTorch 환경이 필요하다. 필요하면 시작 전에 `$env:ARGOS_LAB_PYTHON`에 학습 환경의 python.exe 절대 경로를 지정한다. Q만 실습한다면 4절을 건너뛴다.

~~~powershell
$ErrorActionPreference = "Stop"
$root = Join-Path $env:TEMP ("argos-guide-" + [guid]::NewGuid().ToString("N"))
$catalog = Join-Path $root "projects"
$workspace = Join-Path $root "workspace"
New-Item -ItemType Directory -Path $catalog | Out-Null
$exe = "python"
$common = @("-B", "-m", "argos_research_lab")
if (Test-Path -LiteralPath ./ArgosLab.exe) {
    $exe = (Resolve-Path ./ArgosLab.exe).Path
    $common = @()
}
$common += @("--workspace", $workspace, "--projects", $catalog)
function Invoke-ArgosGuide {
    $output = & $exe @common @args
    if ($LASTEXITCODE -ne 0) { throw "Lab 실행 실패 $args" }
    $output | ConvertFrom-Json
}
$utf8 = [Text.UTF8Encoding]::new($false)
foreach ($base in @("basic", "ppo")) {
    $id = if ($base -eq "basic") { "loss_q" } else { "loss_ppo" }
    $dir = New-Item -ItemType Directory -Path (Join-Path $catalog $id)
    $manifest = Get-Content "./projects/$base/manifest.json" -Raw -Encoding UTF8 | ConvertFrom-Json
    $manifest.id = $id
    [IO.File]::WriteAllText((Join-Path $dir.FullName "manifest.json"), ($manifest | ConvertTo-Json -Depth 12), $utf8)
}
$q = @'
from argos_research_lab.learning import RLAlgorithmBase

class Algorithm(RLAlgorithmBase):
    def Reward(self, transition):
        base = super().Reward(transition)
        return 1.5 * base if transition.after.held > 0 and base < 0 else base
'@
$ppo = @'
from argos_research_lab.tensor import PPOAlgorithm

class Algorithm(PPOAlgorithm):
    def Reward(self, transition):
        base = super().Reward(transition)
        return 1.5 * base if transition.next_held > 0 and base < 0 else base
'@
[IO.File]::WriteAllText((Join-Path $catalog "loss_q/algorithm.py"), $q, $utf8)
[IO.File]::WriteAllText((Join-Path $catalog "loss_ppo/algorithm.py"), $ppo, $utf8)
$recipe = Join-Path $root "loss_ppo.json"
$r = Get-Content ./recipes/ppo.json -Raw -Encoding UTF8 | ConvertFrom-Json
$r.project = "loss_ppo"
[IO.File]::WriteAllText($recipe, ($r | ConvertTo-Json -Depth 12), $utf8)
$listed = Invoke-ArgosGuide projects
foreach ($p in $listed) {
    $p | Format-List id, version, digest
    Get-Content -LiteralPath (Join-Path $catalog "$($p.id)/manifest.json") -Encoding UTF8
    Get-Content -LiteralPath (Join-Path $catalog "$($p.id)/algorithm.py") -Encoding UTF8
}
~~~

이 예제는 선언과 코드만 사용한다. 레시피는 폴더 밖에 둔다. 프로젝트 파일을 읽고 지문과 출처를 확인한 경우에만 다음 블록을 실행한다. 신뢰한 Python을 실행할 권한이 생긴다. 작업자 격리만으로 악성 코드를 차단할 수 없다.

## 3. Q를 등록하고 별도 프로세스에서 복원하기

~~~powershell
$pin = ($listed | Where-Object id -eq "loss_q").digest
Invoke-ArgosGuide trust loss_q --digest $pin | Out-Null
$check = Invoke-ArgosGuide check loss_q
if (-not $check.ok) { throw "Q 검사 실패" }
$check | Format-List epochs, steps, decisions, changed_weights
$j = Invoke-ArgosGuide register loss_q --seed 42 --epochs 2 --cost-bps 10
$done = Invoke-ArgosGuide run $j.id --revision $j.revision
if ($done.status -ne "succeeded") { throw "Q 학습 실패" }
$single = Invoke-ArgosGuide infer $j.id --step 7
$period = Invoke-ArgosGuide replay $j.id
if (($single | ConvertTo-Json -Depth 12) -ne ($period.decisions[7] | ConvertTo-Json -Depth 12)) {
    throw "Q 8번째 판단 불일치"
}
$period | Format-List excess_pct
~~~

각 명령은 새 프로세스다. 2에폭에서 62개 학습 전이, 16개 평가 판단과 양수인 변경 계수 수를 확인한다. 검사 중 첫 에폭에서 저장했다가 복원한 결과와 연속 학습 결과도 대조한다. 동일 조건에서 다른 Q를 비교하려면 [두 프로젝트 인수 절차](DEVELOPMENT.md#새-프로세스에서-인수-시험하기)를 따른다.

## 4. PPO를 학습하고 고정 정책으로 재생하기

~~~powershell
Invoke-ArgosGuide device | Format-List
$pin = ($listed | Where-Object id -eq "loss_ppo").digest
Invoke-ArgosGuide trust loss_ppo --digest $pin | Out-Null
$check = Invoke-ArgosGuide check loss_ppo --recipe $recipe
if (-not $check.ok) { throw "PPO 검사 실패" }
$check | Format-List epochs, steps, decisions, input_dimension, changed_weights
$preview = Invoke-ArgosGuide preview --recipe $recipe
$job = Invoke-ArgosGuide study --recipe $recipe --expected $preview.fingerprint
if ($job.status -ne "succeeded") { throw "PPO 학습 실패" }
$one = Invoke-ArgosGuide evaluate $job.id --recipe $recipe --mode step --step 7
$score = Invoke-ArgosGuide evaluate $job.id --recipe $recipe --mode score
foreach ($field in @("ts", "actions", "account")) {
    $left = $one.decision.$field | ConvertTo-Json -Depth 20 -Compress
    $right = $score.policy.decisions[7].$field | ConvertTo-Json -Depth 20 -Compress
    if ($left -ne $right) { throw "PPO 8번째 판단 불일치 $field" }
}
if ($score.refits -ne 0 -or $score.training_steps -ne 0) { throw "고정 추론 오류" }
$score.metrics | Format-List return_pct, baseline_pct, excess_pct, max_drawdown_pct
~~~

[기본 레시피](recipes/ppo.json)는 두 종목의 5분봉을 6거래일 생성하고 CPU에서 시드 42로 2에폭 학습한다. `check`는 별도의 임시 작업 공간에서만 실행하며 합성·CPU·외부 특징 없는 설정을 사용한다. 에폭 수는 2와 `options.min_epochs` 중 큰 값이다. PPO 검사에는 저장·재개와 고정 추론 대조가 포함된다. 연속 학습과 재개 후 가중치 비교는 소스 저장소의 `tensor_tests/test_tensor.py`와 `tensor_tests/test_controller.py`에서 확인한다.

위 실습에서 PPO 검사 결과는 시장 입력 4개, 전이 276개, 평가 판단 16개였다. `score`의 `excess_pct`는 검증 구간의 보유 대비 차이(%p)다. 정책과 보유의 수익률이 같아도 가중치가 실제로 갱신되고 고정 추론이 재현되면 기능 검사에 성공할 수 있다.

## 5. 보상 외에 바꾸고 싶다면

- **Q 모델** — [linear_q](projects/linear_q/algorithm.py)의 `Execute`와 가중치 갱신 코드를 함께 본다. 입력 필드 6개, 유한한 계수 12개, 목표 보유량 0·1주, 다음 메모리의 규격을 지킨다. [monte_carlo](projects/monte_carlo/algorithm.py)처럼 학습기만 교체해 에피소드 종료 시 갱신할 수도 있다.
- **PPO 모델** — [순환 정책](projects/recurrent_ppo/algorithm.py)은 `recurrent = True`로 LSTM을 쓴다. 입력은 `[B, T, F]` 순서로 배치·시점·특징을 담고, `((logits, values), next_memory)`를 반환한다. 로짓은 `[B, T, 2]`, 가치는 `[B, T]`이며 고정 추론에서는 가치가 None일 수 있다. 시장 입력과 외부 특징 뒤에는 초기 자본으로 나눈 계좌 값과 종목 보유 여부를 붙인다. 위 레시피의 시장 차원은 4, 현금과 보유 여부를 포함한 F는 6이다.
- **PPO 학습기** — [단계별 학습](projects/staged_ppo/algorithm.py)처럼 PPOTrainer 파생 클래스를 `trainer`로 지정한다. 저장 시 옵티마이저와 샘플러 상태까지 검증한다. 현재 [동결 추론](argos_research_lab/tensor.py)은 공통 ActorCritic의 액터 형식을 사용한다. 새 신경망과 연속 행동에는 별도의 추론 계약이 필요하다.
- **모델 크기와 활성화** — 기본 `ActorCritic`은 Tanh 은닉층과 선택적 LSTM을 사용한다. `training.width`는 8·16·32·64·128 중 선택한다. 기본 학습기의 Adam 학습률 0.0003, 할인율 0.99, GAE λ 0.95, PPO clip 0.2 및 활성화 함수는 레시피에서 변경할 수 없다. 가중치 모양이나 모델 연산을 바꿀 때는 [저장 규격](argos_research_lab/tensor_state.py)과 추론 시 모델 재구성까지 확인한다.
- **입력과 평가** — 의사결정 시각까지 공개·수신·생성된 값만 사용한다. 당일 오전에 당일 종가를 사용하지 않는다. 훈련 구간에서만 정규화 통계를 맞추고 검증 구간에서 `score`로 비교한다. 원장 비용·후보·기간·시드를 고정하고 가설 하나만 바꾼다. `final`은 최종 평가 구간을 소모하므로 실습 중 실행하지 않는다.

## 6. 실제 프로젝트로 옮기기

소스판 기본 경로는 저장소의 `projects/`, 설치본은 실행기 옆 `projects/`다. `--projects`는 탐색 루트를 교체한다. 예를 들어 같은 셸의 `& $exe @common ui`로 실습용 폴더를 연다. 화면의 **프로젝트 검사 → 목록 갱신 → 코드 검토 → 승인 → 검사 실행**에서 확인한다. 승인 지문은 작업 공간마다 별도로 관리한다.

- 새 폴더를 밖에서 완성한 다음 옮긴다. 불완전한 폴더, 추가 파일, 캐시, 링크, BOM은 목록 조회나 승인을 막는다. ID와 폴더명을 일치시킨다. 영문 소문자로 시작해 소문자·숫자·밑줄·하이픈으로 64자 이내로 짓는다. Windows 예약어와 내장 전략명 `cash`, `hold`, `rule`, `all_hold`, `shared_q`를 피한다.
- `manifest.json`과 `algorithm.py` 옆에 선택적으로 `requirements.txt`를 추가한다. 직접 가져올 패키지는 `packaging==24.2`처럼 정확한 버전으로 한 줄씩 적는다. 표준 라이브러리와 `argos_research_lab.learning`을 사용한다. torch 모드에서만 `argos_research_lab.tensor`, `torch`, `torch.nn`을 사용할 수 있다. 승인한 패키지는 두 방식에서 모두 사용할 수 있다. 외부 입출력·네트워크 호출은 학습기에서 하지 않는다.
- 코드·선언·의존성 파일이 바뀌면 목록을 갱신하고 다시 검토·승인한다. 과거 결과를 재생하려면 당시 소스·레시피·런타임·휠을 보존한다. 학습 결과·원본 시세·키는 프로젝트에 복사하지 않는다.
- 학습 도중 프레임워크가 바뀌면 추론이 거부될 수 있다. `show`의 `spec.environment.engine`과 새 `preview`의 `conditions.environment.engine`을 대조한다. 달라졌다면 당시 코드에서 재생하거나 변경된 버전으로 새 실험을 등록한다.
- 동료에게는 변경한 가설과 프로젝트 버전, 실행 ID, 레시피와 데이터 지문, 시드, 비용, 재개·재생 검사 결과 및 미실행 범위를 함께 전달한다.

## 7. AI에게 새 실험을 맡기는 예시

> [작업 규칙](projects/AGENTS.md)과 이 문서를 읽고 `projects/loss_ppo`에 새 정책을 만들어 줘. 기본 PPO와 같은 입력과 학습기를 사용해. 체결 후 보유량이 양수일 때만 음수 보상을 1.5배로 바꿔. 공통 코드와 기준 전략은 그대로 유지해. 레시피는 프로젝트 밖에 두고 두 정책의 데이터·비용·시드·에폭을 맞춰 줘. 합성 자료로 검사와 학습, 재시작 후 단건·기간 추론을 검증해. 실제 조회나 주문, 최종 평가 구간 열람 없이 결과를 비교해 줘.

검토할 때는 변경된 보상과 실제 비용 차감 후 수익을 구분한다. 결과가 달라졌다면 첫 번째로 행동이 달라진 시점의 관측·직전 메모리·체결·실제 잔고부터 대조한다.
