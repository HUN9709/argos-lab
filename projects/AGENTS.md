# ARGOS Lab 0.13 알고리즘 프로젝트 작업 지침

Q와 PPO를 구현할 때는 [강화학습 알고리즘 개발 지침](../RL_ALGORITHM_GUIDE.md)의 입력·보상 단위와 예제별 검증 절차를 참고한다.

새 알고리즘은 이 디렉터리 아래 **새 폴더 하나**로 추가한다. 기존 프로젝트, 프레임워크, 화면 목록, 실행 파일을 수정하지 않고 등록부터 비교까지 검증한다. 자세한 예와 재현 명령은 [개발 지침](../DEVELOPMENT.md)에 있다.

## 1. 먼저 실험 범위를 고른다

| 과제 | 참고할 예제 | 바꾸는 지점 |
|---|---|---|
| 합성 단일 종목으로 첫 프로젝트 추가 | [basic](basic/algorithm.py) | 기본 정책과 학습기를 상속 |
| 보상만 변경 | [trade_penalty](trade_penalty/algorithm.py) | Reward |
| 관측을 다른 모델로 해석 | [linear_q](linear_q/algorithm.py) | Execute와 모델에 맞는 학습기 |
| 학습 순서·갱신 방식만 변경 | [monte_carlo](monte_carlo/algorithm.py) | CreateTrainer와 TrainerBase.Train |
| 단일·다종목 PPO, 순환 정책, 단계별 학습 | [ppo](ppo/algorithm.py), [recurrent_ppo](recurrent_ppo/algorithm.py), [staged_ppo](staged_ppo/algorithm.py) | schema 2 선언과 PPOAlgorithm |

schema 1 과제에는 Python 표준 라이브러리와 argos_research_lab.learning만 필요하다. CPU에서 키, 계좌, 다운로드 없이 합성 자료로 완료할 수 있다.

## 2. 폴더와 필수 두 파일을 만든다

1. 기존 ID와 겹치지 않게 소문자로 시작하는 1~64자의 영문 소문자·숫자·밑줄·하이픈 조합을 쓴다. Windows 장치명은 제외한다.
2. 프로젝트 디렉터리에는 UTF-8 BOM 없는 manifest.json과 algorithm.py를 둔다. 추가 패키지가 있으면 [환경 지침](../ENVIRONMENTS.md)에 따라 requirements.txt에 정확한 버전을 적고 코드 검토 후 별도로 설치를 승인한다. 링크, 추가 파일, 하위 디렉터리, 바이트코드 캐시는 거부된다. 직접 import해서 검사하면 캐시가 생길 수 있다.
3. schema 1의 선언 예시는 다음과 같다. 폴더명도 my_policy로 맞춘다.

~~~json
{"schema":1,"id":"my_policy","version":"1.0.0","entry":"algorithm:Algorithm"}
~~~

4. algorithm.py에는 무인자로 생성 가능한 최상위 Algorithm 클래스를 하나 선언한다. 모듈 본문에서 학습·출력·파일 I/O를 실행하지 않는다.

~~~python
from argos_research_lab.learning import RLAlgorithmBase


class Algorithm(RLAlgorithmBase):
    def Reward(self, transition):
        reward = super().Reward(transition)
        return reward
~~~

## 3. schema 1에서 지켜야 할 계약

- 보상 과제는 Reward만 바꾼다. transition.net_change는 체결 비용이 반영된 순자산 차이다. 기본 보상은 초기 현금 대비 bp다. 금액과 bp를 혼용하지 않는다. 훈련 보상과 성과 원장을 분리한다.
- Execute(self, observation, memory)는 현재 관측과 이전 메모리에서 목표 수량 0주·1주의 유한한 점수 두 개와 다음 메모리를 만든다. 반환은 PolicyOutput((score0, score1), observation.close) 형식이다. 관측 필드는 symbol, step, open, close, cash, held이며 첫 memory는 None이다. 미래 시가·평가 데이터·내부 원장에 접근하지 않는다.
- 기본 학습기는 이전 종가와 현재 종가의 방향, 보유 여부, 목표 수량으로 Q 표의 인덱스를 결정한다. 기본 방식에서 memory는 직전 종가다. 모델 표현을 바꾸면 학습기 갱신 위치도 함께 맞춘다.
- 가중치는 유한한 수치 12개다. 학습 중에만 바꾸고 추론에서는 고정한다. 평가의 동점은 현 상태를 유지한다. 매매 판단을 임의 난수, 시스템 시각, 전역 상태에 의존시키지 않는다.
- 직접 학습기를 만들 때는 훈련 전용 ctx.bars, SyntheticMarket과 DecisionRunner를 사용한다. 종가를 보고 다음 시가에 체결한다. 시드는 에폭에 따라 재현하고 에폭마다 상태 저장 콜백을 호출한 뒤 ctx.progress를 정확히 한 번 호출한다. 반환 키는 initial_weights, weights, metrics다. metrics에 epochs, steps, changed_weights를 넣는다. 구체적인 저장·복원 순서는 monte_carlo 예제에 있다.
- 로컬 신뢰 승인은 특정 파일 바이트에만 적용된다. 코드를 검토한 뒤 해당 프로젝트만 승인한다. 작업자 격리는 악성 코드를 가두는 OS 보안 경계가 아니다.

## 4. schema 2 PPO에서 지켜야 할 계약

- 종목이 하나여도 실제 시세로 PPO를 실험할 때는 `schema=2`, `engine=torch`를 쓴다. 선언의 `inputs`와 실제 레시피를 함께 확인한다. 임의 입력 길이·차원을 처리할 수 있는 정책에만 `options.editable_inputs=true`를 설정한다. 시세와 외부 특징 합계는 512차원 이하다. 계좌 항목의 마지막은 `held`로 둔다.
- [전처리 순서](../RL_ALGORITHM_GUIDE.md#ppo에서-전처리와-판단을-구분하기)를 확인한다. `Execute`에는 표준화된 시장 입력과 계좌 상태가 전달된다. 표준화된 가격을 나눠 전일 대비 변화율을 계산하지 않는다. `Train`에서만 원본을 변환하면 고정 추론과 달라진다. `Preprocess`, `BuildState`, `CreatePreprocessor`를 자동 호출하는 인터페이스는 아직 없다.
- `PPOAlgorithm.Execute(observation, memory)`는 `[B,T,F]` 텐서와 메모리를 받아 `((logits, values), next_memory)`를 반환한다. 로짓은 `[B,T,2]`, 가치는 `[B,T]`이며 동결 추론에서는 가치가 없을 수 있다. 입력 변환은 경험 수집, 배치 갱신, 재생에서 일치시킨다. 배치의 미래 시점을 참조하지 않는다.
- `Reward(transition)`의 기본값은 `100 * transition.net_change / transition.capital`이다. 이미 체결 비용을 반영한다. `target`은 행동 0·1이고 `next_held`는 결과 수량이다. 주문 거절과 부분 체결을 고려한다.
- 학습기를 바꾸려면 `PPOTrainer`를 상속해 `trainer`에 지정한다. 기본 모델의 폭은 8·16·32·64·128 중 선택하고 은닉층은 Tanh를 사용한다. 새 모델을 학습 단계에서만 교체하면 저장 및 재생 호환성을 보장할 수 없다. 기존 계약을 넘어가는 요구는 필요한 코어 변경과 검증 범위를 먼저 명시한다.

## 5. 새 프로세스로 인수 시험한다

Lab 루트에서 CLI를 쓴다. 소스판은 python -B -m argos_research_lab, Windows 설치본은 ArgosLab.exe다. 두 실행기 모두 명령 앞에 --workspace와 --projects를 받을 수 있다. 설치본에는 기존 실행기를 그대로 사용하고 외부 프로젝트 폴더를 지정하면 된다.

1. 임시 작업 공간에서 `projects`로 새 ID와 기준 정책을 찾는다. 선언·소스·의존성을 검토하고 해당 지문만 `trust`로 승인한다. 추가 패키지는 [환경 관리](../ENVIRONMENTS.md)에서 별도 승인하고 설치한다. 파일 변경 후 재승인한다.
2. **Q**는 두 프로젝트에 `check`를 실행한다. 같은 seed, epochs, cost-bps로 `register`하고 응답 id와 revision으로 `run`한다. 새 프로세스에서 `show`, `infer --step 7`, `replay`, `compare`를 실행한다. 체크포인트 복원 결과와 연속 학습을 비교한다.
3. **PPO**는 외부 특징이 없는 CPU 합성 레시피로 `check <id> --recipe <파일>`을 실행한다. 검토한 레시피로 `preview`, `study --expected <지문>`, `evaluate --mode score`와 `evaluate --mode step --step 7`을 실행한다. 각 명령에 레시피를 지정하고 두 평가에는 같은 학습 실행 ID를 쓴다. 단건과 기간의 여덟 번째 판단이 일치하고 추가 학습 횟수가 0인지 확인한다. 구체적인 명령은 [PPO 실습](../RL_ALGORITHM_GUIDE.md#4-ppo를-학습하고-고정-정책으로-재생하기)에 있다.
4. 실패하면 원인을 고치고 변경된 소스를 다시 검토한다. 입력·원장·기준 전략·테스트 기대값을 바꿔 결과를 맞추지 않는다. 훈련 결과, 체크포인트, 시세 원본, 키는 프로젝트 폴더나 Git에 넣지 않는다.
5. 최종 보고에는 변경한 파일, 검증 명령과 결과, 실패 또는 미실행 범위를 적는다. 합성 수익률은 동작 검증용이다. 실제 수익성이나 주문 승인으로 해석하지 않는다.
