# ARGOS Lab 알고리즘별 가상환경

## 어떤 파일을 바꾸면 되나

| 목적 | 파일과 위치 | 적용 범위 |
|---|---|---|
| Lab 실행·개발·빌드 | 저장소 루트의 `requirements.txt`, `requirements-dev.txt`, `requirements-build.txt` | Lab 본체와 도구 |
| CPU 또는 CUDA 학습기 | 루트의 `requirements-rl.txt`와 `requirements-rl-cpu.txt` 또는 `requirements-rl-cu128.txt` | 여러 PPO 프로젝트가 참조하는 공통 환경 |
| 새 알고리즘에서만 쓸 라이브러리 | `projects/<id>/requirements.txt` | 해당 프로젝트의 해당 버전 |

Windows x64 소스 개발 기준은 CPython 3.13.9이며 지원 범위는 3.12와 3.13이다. [소스판 설치 방법](README.md#소스-개발용-python-환경)을 따른다. 설치본은 동봉된 Python을 사용한다. 일반 Q 프로젝트는 별도 Python 설치 없이 실행할 수 있다. PPO는 별도 학습 환경이 필요하다. 기존 환경을 쓰려면 Lab을 시작할 셸에서 `$env:ARGOS_LAB_PYTHON`에 해당 python.exe의 절대 경로를 지정한다.

## 새 프로젝트 추가

1. 처음에는 [basic](projects/basic) 또는 [ppo](projects/ppo) 폴더를 복사하고 폴더명과 manifest.json의 id를 일치시킨다.
2. 추가 패키지가 필요할 때만 같은 폴더에 UTF-8 `requirements.txt`를 만든다. 예를 들어 `packaging==24.2` 한 줄을 적으면 algorithm.py에서 `import packaging`을 쓸 수 있다. 입력과 보상 예시는 [개발 지침](RL_ALGORITHM_GUIDE.md)을 따른다.
3. **프로젝트 검사 → 목록 갱신 → 프로젝트 선택 → 코드 검토 → 이 버전 승인**에서 코드와 요구 목록을 검토한다. 추가 패키지가 없으면 바로 **검사 실행**으로 넘어간다.
4. 패키지가 있다면 **환경 관리 → 설치 출처 → 설치 계획 확인**을 누른다. 기본값은 오프라인이다. 화면에 표시된 작업 공간의 `wheels` 폴더에 Python 버전과 OS에 맞는 휠 및 하위 의존성 휠을 넣는다. 온라인이 필요하면 **온라인 · PyPI**를 선택한다. 설치할 직접 의존성과 하위 의존성 설치 동의를 확인하고 **승인하고 설치**를 누른다. 화면에서 발급한 승인은 한 번만 유효하며 5분 후 만료된다.
5. **준비 완료**와 실제 설치 목록을 확인한 뒤 **검사 실행**으로 학습·저장·재개·추론을 확인한다. 확인 후 실험 설계에서 학습을 시작한다. 프로젝트를 추가할 때 Lab 재빌드나 재시작은 필요 없다.

### 허용 형식

한 줄에 `배포명==정확한버전`을 쓴다. 빈 줄과 # 주석은 허용한다. 최대 64개, 16 KiB다. URL, Git, 로컬 경로, 옵션, 범위 지정, 소스 빌드와 편집 가능 설치는 거부한다. 프로젝트에는 manifest.json, algorithm.py와 선택적 requirements.txt만 둔다. 파이썬 모듈 이름이 배포명과 다를 때는 [지원하는 별칭](argos_research_lab/pins.py)을 확인한다. 직접 import할 패키지는 직접 선언한다.

torch 자체와 설치 도구, 표준 라이브러리, Lab의 이름은 예약되어 있다. PPO의 torch·NumPy·psutil 등 공통 학습 환경 버전은 프로젝트에서 교체할 수 없다. 예를 들어 NumPy를 직접 참조하려면 공통 환경과 같은 버전을 선언한다. 다른 torch 버전이 필요하면 별도 학습 환경을 만들고 그 Python으로 Lab을 다시 시작한다.

## 명령줄에서도 같은 절차로 설치

다음은 Windows 설치 폴더에서 `my_policy`를 추가한 경우다. 소스판에서는 `.\ArgosLab.exe`를 `.\.venv\Scripts\python.exe -B -m argos_research_lab`로 바꾼다. 별도 작업 공간은 각 명령 앞부분에 같은 `--workspace D:\LabData`를 붙인다.

```powershell
.\ArgosLab.exe projects
# 파일과 지문을 확인한 후 출력된 digest로 바꾼다.
.\ArgosLab.exe trust my_policy --digest <digest>
.\ArgosLab.exe env-status my_policy
.\ArgosLab.exe env-plan my_policy --source offline
# 설치 계획을 확인한 후 해당 계획의 approval로 바꾼다.
.\ArgosLab.exe env-install my_policy --source offline --approve <approval>
.\ArgosLab.exe check my_policy
```

PyPI를 사용하려면 계획과 설치 두 곳에서만 `--source pypi`를 선택한다. CLI의 approval은 계획 내용에 대한 지문이다. 코드, 패키지 목록이나 로컬 휠이 바뀌면 다시 확인해야 한다. PyPI 방식은 설치 시점에 하위 버전을 결정하므로 계획 시점에는 하위 파일까지 확정할 수 없다. 재현이 중요하면 확인한 휠 전체를 별도로 보관하고 오프라인 설치를 사용한다.

## 실행·복구 원칙

- 프로젝트 탐색이나 코드 승인만으로 패키지를 설치하지 않는다. 전용 환경은 작업 공간의 `environments/<id>/<환경 식별자>/` 아래에 만든다. 패키지가 없으면 첫 실행에 pip가 없는 빈 가상환경을 만든다. 프로젝트 폴더나 기존 Python에 직접 설치하지 않는다.
- 워커는 전용 환경에서 격리 옵션으로 시작한다. 사용자 site-packages와 .pth 시작 코드를 읽지 않는다. PPO에서만 공통 학습기 패키지 목록을 허용한다. 이 구조는 패키지 충돌 방지가 목적이다. 네이티브 확장 등을 포함한 악성 코드의 실행을 완전히 차단하지 못하므로 신뢰할 수 있는 코드와 휠만 승인한다.
- 파일 추가·삭제·수정은 프로젝트 지문과 새 환경 선택에 반영된다. 실험에는 Python, 공통 학습 패키지 버전, 직접·하위 패키지 버전과 추가 설치 휠의 SHA-256을 기록한다. 재개와 재생은 기존 기록에 맞아야 한다. 비교는 각 실행의 환경을 개별 검증하고 데이터·비용 등 공통 조건을 대조한다.
- 설치 중 오류가 나면 기존 환경을 유지한다. 누락된 휠, 버전 충돌, Python 호환성을 확인한 뒤 다시 계획한다. 설치 파일이 바뀌면 해당 환경 사용을 중단하고 다시 승인해 설치한다. 추가 패키지가 없는 환경은 자동 재생성한다. 사용 중인 가상환경에 직접 pip를 실행하지 않는다.
- 환경 폴더는 데이터셋 정리와 별도로 관리된다. 이전 버전을 자동 삭제하지 않는다. 이전 앱에서 만든 실행은 코드·환경 지문이 달라 재생되지 않을 수 있으므로 원래 설치와 프로젝트 및 학습 환경을 보관한다.
