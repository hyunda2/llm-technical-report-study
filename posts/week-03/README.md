# 03주차 — DeepSeekMoE

> **핵심:** 같은 Expert FFN 예산을 더 작은 단위로 골라 쓰고, 공통 부분은 항상 켜지는 Shared Expert에 맡겨 Routed Expert의 중복을 줄이려는 구조임.

- 논문: [DeepSeekMoE: Towards Ultimate Expert Specialization in Mixture-of-Experts Language Models](https://arxiv.org/abs/2401.06066)
- 최초 공개: 2024-01-11, 확인한 arXiv 이력은 v1만 있음. 정식 학회·학술지 채택 정보는 확인 필요.
- 저자·당시 소속: Damai Dai 외 16명, DeepSeek-AI·베이징대·칭화대·난징대. [원문 저자·소속](https://arxiv.org/html/2401.06066v1).
- 공식 코드·가중치: [DeepSeek-MoE](https://github.com/deepseek-ai/DeepSeek-MoE) · [16B Base 구현](https://huggingface.co/deepseek-ai/deepseek-moe-16b-base).

📝는 제공한 메모, 🔎는 원문에 근거한 GPT 보충 설명임. [메모 원본](notes-original.md) · [제공된 Q&A](qa-original.md).
이번에는 메모의 문제의식과 계산 예시를 중심으로 원문의 구조·실험을 보충함.

## 1. 왜 Expert Specialization을 문제 삼았나?

📝 “GShard처럼 N개 중 Top-K를 켜는 구조는 Expert Specialization에 어려움을 겪는다”는 문장에서 출발함.
여기서 전문화는 각 Expert가 **겹침이 적고 초점이 있는 지식**을 익힌다는 뜻임.
핵심 질문은 **Expert 수를 늘렸는데 실제로는 비슷한 지식을 중복해서 배우는 것 아닌가?**임.

메모에서 짚은 두 이유를 원문의 용어로 풀면 다음과 같음.

| 문제 | 저자의 설명 | 대응 아이디어 |
| --- | --- | --- |
| Knowledge Hybridity, 지식 혼재 | 큰 Expert 소수에 서로 다른 지식이 한데 들어가 토큰에 필요한 부분만 쓰기 어려움 | Expert를 작은 단위로 나누고 더 다양한 조합을 선택함 |
| Knowledge Redundancy, 지식 중복 | 여러 Expert가 각각 공통 지식을 배워 파라미터가 중복됨 | 항상 활성화되는 Shared Expert로 공통 부분을 분리함 |

🔎 이는 저자의 문제 설정과 설계 가설임. Expert 수가 적으면 언제나 전문화가 실패한다거나, 이 방법으로 지식이 완전히 겹치지 않게 된다는 정리는 아님.
2주차 Mixtral에서 본 “Expert는 도메인별로 깔끔히 나뉘지 않음”과도 구분해야 함.
DeepSeekMoE가 목표로 하는 전문화는 사람처럼 수학·의학 담당 이름표를 미리 붙이는 방식이 아님.

근거: [§1·Figure 2](https://arxiv.org/html/2401.06066v1).

## 2. 작은 Expert를 더 많이 고르기

### Q1. Intermediate Dimension은 무엇인가?

**A:** 토큰의 모델 차원 `d`를 FFN 안에서 확장하는 중간 너비 `d_ff`이며, 출력은 다시 `d`차원으로 돌아옴.

제공된 Q&A는 다음 두 행렬의 기본 FFN으로 설명했음.

```text
x: d차원 → Up: d_ff차원 → 활성화 함수 → Down: d차원
```

🔎 행벡터 `x`를 쓰면 Up 행렬의 열 `w_i`와 Down 행렬의 행 `v_i`를 짝지어 다음처럼 볼 수 있음.

```math
\operatorname{FFN}(x)=\sum_{i=1}^{d_{\mathrm{ff}}}\phi(xw_i)\,v_i,
\qquad w_i\in\mathbb{R}^{d\times1},\quad v_i\in\mathbb{R}^{1\times d}
```

중간 채널마다 입력에서 계산한 스칼라에 출력 방향 벡터를 곱해 더하는 설명임.
원래 Q&A 식은 행·열벡터 표기가 섞여 있어 위처럼 맞춤.
`d_ff`가 커지면 파라미터와 주요 행렬 곱 계산량이 그 너비에 비례해 증가함.

> 🔎 **기본형과 실제 구현:** “FFN은 행렬 두 개”는 설명용 기본형임. 공개 DeepSeekMoE 16B 구현은 Gate·Up·Down 세 행렬의 SwiGLU를 사용함; 이 경우에도 주요 파라미터 수는 `3 × d × d_ff`로 중간 너비에 비례함. `d_ff=4d` 역시 보편 법칙은 아님.

근거: [공식 Expert 구현](https://huggingface.co/deepseek-ai/deepseek-moe-16b-base/blob/main/modeling_deepseek.py), [2주차 SwiGLU 설명](../week-02/README.md).

### Q2. 왜 크기는 줄이고 활성 개수는 늘리는가?

**A:** 토큰당 사용하는 FFN 용량을 유지하면서 지식을 선택하는 묶음을 더 잘게 만들기 위함임.

📝 메모의 방향이 맞음: Expert 하나를 `m`개로 나누므로 **각각의 중간 너비는 1/m로 줄임**.
제공된 GPT 답변의 첫 문장은 이를 교정하는 말투지만, 원래 메모에도 이미 `1/m`로 적혀 있었음.

같은 `d`에서 `N=16, K=2, m=4`로 두는 예시임. 너비 4,000·1,000은 설명용 숫자임.

| 항목 | 기존 Top-2 | Fine-grained |
| --- | ---: | ---: |
| Expert 수 | 16 | 64 |
| Expert 하나의 중간 너비 | 4,000 | 1,000 |
| 토큰당 선택 | 2 | 8 |
| 활성 중간 채널의 총량 | 2 × 4,000 = 8,000 | 8 × 1,000 = 8,000 |
| 선택 가능한 Expert 집합 수 | 120 | 4,426,165,368 |

큰 묶음 두 개를 통째로 고르는 대신 작은 묶음 여덟 개를 조합함.
작게 만들기만 하고 계속 두 개만 켜면 활성 채널이 2,000개로 줄어 계산 예산이 달라짐.
그래서 활성 수를 `mK`로 늘려 **같은 양을 더 세밀하게 선택하는 효과**를 비교함.

```math
\binom{16}{2}=120,\qquad \binom{64}{8}=4{,}426{,}165{,}368
```

🔎 조합 수 증가는 선택의 가능성이 늘었다는 뜻임. 실제로 모든 조합을 쓰거나, 조합마다 독립적인 지식이 생겼거나, 성능이 그 비율만큼 좋아졌다는 뜻은 아님.
또한 이는 구조 설계임; 이미 학습한 큰 FFN을 잘라 원래 기능을 보존하는 모델 변환 절차를 제안한 것으로 읽지 않음.

근거: [§3.1·Figure 2(b)](https://arxiv.org/html/2401.06066v1).

### Q3. 왜 계산량과 전체 파라미터 수가 같은가?

**A:** 같은 종류의 FFN에서 크기 감소 `1/m`과 개수 증가 `m`이 상쇄되기 때문임.

FFN의 행렬 개수에 따른 상수를 `c`로 두면 기본형은 2, SwiGLU는 3임.

```math
\begin{aligned}
P_{\mathrm{before}}&\approx cNd\,d_{\mathrm{ff}},&
P_{\mathrm{after}}&\approx c(mN)d\,\frac{d_{\mathrm{ff}}}{m}=cNd\,d_{\mathrm{ff}},\\
C_{\mathrm{before}}&\propto cKd\,d_{\mathrm{ff}},&
C_{\mathrm{after}}&\propto c(mK)d\,\frac{d_{\mathrm{ff}}}{m}=cKd\,d_{\mathrm{ff}}.
\end{aligned}
```

`P`는 Expert 가중치 수, `C`는 토큰당 주요 FFN 행렬 곱의 계산량에 비례하는 항임.
Multiply-add를 몇 FLOPs로 세는지 등 공통 상수는 생략함.

🔎 **동일한 것은 주로 Expert FFN 예산**임. Router의 점수 수는 N→mN으로 늘고, 작은 행렬의 실행·토큰 분배·통신 비용도 달라질 수 있음.
따라서 Q&A의 “Router 증가는 무시할 만함”을 모든 모델·장치에 일반화하지 않음.
논문 §5.1.2도 16B에서는 너무 작은 Expert가 계산 효율을 낮출 수 있어 더 잘게 나누지 않았다고 설명함.

## 3. 공통 지식은 Shared Expert로 분리하기

📝 두 번째 방법은 **Router와 무관하게 매 토큰에 항상 켜지는 Shared Expert**를 두는 것임.
서로 다른 Routed Expert가 같은 공통 지식을 따로 배우는 낭비를 줄이려는 목적임.

기호를 구분하면 다음과 같음.

| 구분 | 수 |
| --- | --- |
| 세분화 뒤 전체 Expert | mN |
| 항상 켜는 Shared Expert | K_s |
| 선택 가능한 Routed Expert | mN − K_s |
| 토큰당 선택하는 Routed Expert | mK − K_s |
| Shared 포함 토큰당 활성 Expert | mK |

Shared를 기존 활성 수 위에 추가하면 비용이 늘므로, 고정된 예산 안에서 Shared가 차지한 만큼 Routed 선택을 줄임.
위의 64개·8개 활성 예시에 Shared 하나를 두면 **1 Shared + 63 Routed 중 7개**가 됨.
이때 가능한 Routed 조합은 `C(63,7)=553,270,671`로 감소하지만, 공통 부분의 중복을 줄이는 것이 별도의 목표임.

```mermaid
flowchart LR
    X["같은 토큰 표현 x"] --> S["Shared Expert: 항상 실행"]
    X --> R["Router: Routed 점수 계산"]
    X --> E["선택한 작은 Routed FFN들"]
    R --> E
    S --> Y["Shared 출력 합 + Routed 출력 가중합"]
    E --> Y
    X --> O["Residual로 x를 더해 다음 층으로"]
    Y --> O
```

🔎 Shared와 Routed는 같은 입력을 병렬로 처리하는 가지임. Shared 출력이 Routed의 입력으로 들어가는 직렬 구조가 아님.
논문 식 (9)–(11)은 Shared 출력을 계수 1로 더하고 선택된 Routed 출력에만 Router 점수를 곱함.
사람이 공통 지식 정답을 별도로 주는 것이 아니라, 항상 학습·사용되는 경로라는 구조로 역할 분화를 유도함.

> 🔎 **2주차와 연결:** 모든 MoE가 선택한 Gate의 합을 1로 재정규화하는 것은 아님. 공개 16B 설정은 `norm_topk_prob: false`이며, 구현은 Routed 전체 Softmax에서 고른 점수를 그대로 사용함. Mixtral의 선택된 둘 안에서 정규화하는 방식과 구분함.

근거: [§3.2·Figure 2(c)](https://arxiv.org/html/2401.06066v1) · [공식 config](https://huggingface.co/deepseek-ai/deepseek-moe-16b-base/blob/main/config.json).

## 4. 전문화와 부하 균형은 같은 문제가 아님

📝 메모의 두 Balance Loss는 Expert가 기능을 다르게 익히는 목표와 별개로, 일부 Expert만 선택되거나 특정 GPU가 병목이 되는 문제를 다룸.

| 손실 | 방지할 문제 | 왜 둘을 나누는가 |
| --- | --- | --- |
| Expert-level | 일부 Expert만 선택돼 다른 Expert가 충분히 학습되지 않는 Routing Collapse | 사용되지 않는 Expert가 생기지 않도록 함 |
| Device-level | Expert를 나눈 GPU 중 한 장치에 토큰이 몰림 | 모든 Expert의 사용량을 똑같이 강제하기보다 장치별 총부하를 맞춤 |

🔎 지나치게 강한 Expert 균등화는 입력에 맞는 선택을 제한할 수 있어, 저자는 작은 Expert-level 계수와 더 큰 Device-level 계수를 제안함.
Expert별 부하가 달라도 같은 GPU에 배치된 Expert들의 합이 비슷하면 장치별 계산은 균형적일 수 있음.

Routed 수를 `N_r=mN−K_s`, 토큰당 Routed 선택을 `K_r=mK−K_s`라 두면 원문 식 (12)–(14)는 다음과 같음.

```math
L_{\mathrm{ExpBal}}=\alpha_1\sum_{i=1}^{N_r} f_iP_i,
\qquad
f_i=\frac{N_r}{K_rT}\sum_{t=1}^{T}\mathbf{1}[t\text{ selects }i],
\qquad
P_i=\frac{1}{T}\sum_{t=1}^{T}s_{i,t}
```

`T`는 집계 토큰 수, `s`는 전체 Routed Softmax 점수임.
이 식의 `f_i`는 단순 배정 비율에 `N_r/K_r`를 곱했으므로, 균등 배정이면 `f_i=1`임.
1주차 식의 배정 비율과 정규화 위치가 다르며 `P_i`를 통해 학습 신호가 흐름.

> ✅ **제안과 실험 구분:** 2B 실험은 모델 전체를 한 GPU에, 16B는 Pipeline Parallelism을 쓰되 같은 층의 모든 Expert를 한 장치에 두었음. 두 설정 모두 Device-level Loss를 사용하지 않았고 학습 중 Token Drop도 하지 않았음. “모든 크기의 실험에서 두 손실을 함께 더함”은 아님.

근거: [§3.3·§4.1.3·§5.1.2](https://arxiv.org/html/2401.06066v1).

## 5. 실제로 무엇이 좋아졌나? — 원문 보충

### 5.1 같은 예산의 GShard 비교

🔎 **논문 Table 1:** 9층·Hidden 1,280 규모에서 같은 학습 데이터·Hyperparameter로 100B 토큰을 학습한 Base 모델 비교임.
GShard와 DeepSeekMoE는 총 2.0B·활성 약 0.3B·2K 토큰당 4.3T FLOPs로 맞춤.

| 지표·평가 조건 | GShard 2B | DeepSeekMoE 2B |
| --- | ---: | ---: |
| Pile Cross-entropy Loss ↓ | 1.867 | 1.808 |
| HellaSwag 정확도, 0-shot ↑ | 50.5% | 54.8% |
| HumanEval Pass@1, 0-shot ↑ | 3.7% | 4.9% |
| TriviaQA EM, 5-shot ↑ | 10.2% | 16.6% |

같은 FFN 예산에서 성능 차이가 나는지가 메모의 “고르는 단위만 바꾼다”는 설명을 확인하는 비교임.
저자의 통제된 재구현 비교이며 각 원논문의 서로 다른 데이터·규모 결과를 그대로 나열한 표가 아님.

### 5.2 “전문화됐다”는 근거는 무엇인가?

🔎 성능 향상만 보고 전문화를 단정하지 않고, 2B 모델에서 다음 분석을 수행함.

- **분리 실험, §4.4:** 총·활성 파라미터를 맞추고 Shared 도입과 세분화 정도를 각각 바꿔 효과를 확인함.
- **선호 Routed Expert 비활성화, Figure 4:** 각 토큰의 상위 Expert 일부를 못 쓰게 한 뒤 다시 Routing하면 비교 GShard×1.5보다 손실이 더 민감하게 악화됨; 저자는 Routed 간 대체 가능성·중복이 낮다는 근거로 해석함.
- **Shared 교체, §4.5:** Shared 하나를 끄고 Routed 하나를 더 켜 계산량을 유지해도 Pile Loss가 1.808→2.414로 악화됨; Shared와 Routed의 역할이 서로 쉽게 대체되지 않는다는 근거임.

이 분석의 2B 모델은 **1 Shared + 63 Routed 중 7개** 설정임.
실험은 분업의 간접 증거이며, “각 Expert의 지식이 완전히 Non-overlapping임”이나 “어느 Expert가 무슨 분야를 담당함”을 직접 증명하지는 않음.
손상에 민감하다는 사실에는 라우팅 의존성도 작용할 수 있다는 점은 GPT의 비판적 해석임.

### 5.3 16B로 키웠을 때

🔎 실제 16B 모델은 **2 Shared + 64 Routed 중 6개**, 총 활성 8개임.
28층·Hidden 2,048이며 첫 FFN은 Dense로 남김; 너무 느린 첫 층 부하 균형 수렴을 이유로 제시함.
위 64개 전체 예시와는 별도의 실험 설정이므로 전체 Expert가 66개라는 사실을 억지로 같은 `mN=64` 예시에 맞추지 않음.

공식 설정에서 작은 Expert 중간 너비는 1,408임. `intermediate_size: 10944`는 첫 Dense FFN 쪽 설정이므로 **1,408이 10,944의 정확한 1/4이라고 계산하면 안 됨**.
논문의 “표준 FFN 대비 상대 크기 0.25”와 실제 모듈별 설정을 구분함.

**Table 4의 Base 모델 비교:** 둘 다 2T 토큰을 학습했지만 데이터 구성은 같지 않으며, 아래 FLOPs는 4K 토큰당 수치임.

| 항목·조건 | Llama 2 7B | DeepSeekMoE 16B |
| --- | ---: | ---: |
| 전체 / 활성 파라미터 | 6.7B / 6.7B | 16.4B / 2.8B |
| FLOPs / 4K 토큰 | 187.9T | 74.4T |
| HellaSwag 정확도, 0-shot | 75.6% | 77.1% |
| GSM8K EM, 8-shot | 15.5% | 18.8% |
| HumanEval Pass@1, 0-shot | 14.6% | 26.8% |
| MMLU 정확도, 5-shot | 45.8% | 45.0% |

계산량 비율은 약 **39.6%**임. 실제 지연·학습 시간·메모리가 모두 39.6%라는 뜻은 아님.
코드·수학 우위에는 데이터 구성 차이도 있으므로 모든 차이를 MoE 구조의 효과로 돌릴 수 없음.
같은 2T 학습 코퍼스를 쓴 Dense DeepSeek 7B와의 비교는 Table 3에 따로 있음.

근거: [§4·Table 1·Figure 3–6](https://arxiv.org/html/2401.06066v1) · [§5·Table 3–4](https://arxiv.org/html/2401.06066v1) · [공식 평가 요약](https://github.com/deepseek-ai/DeepSeek-MoE).

## 6. 이전 논문과 연결·결론

| 1주차 Switch | 2주차 Mixtral | 3주차 DeepSeekMoE |
| --- | --- | --- |
| Top-1으로 단순화·안정화 | Top-2 공개 모델과 실제 Routing 관찰 | 작은 Expert 조합 + Shared 분리로 용량 활용 개선 |
| 부하 균형·Capacity·정밀도 | 전체/활성 파라미터·가중합 | 지식 혼재·중복과 전문화의 실험적 근거 |

📝 “DeepSeek-V2·V3가 쓰는 MoE가 여기서 나옴”이라는 메모는 맞는 연결임.
[V2 §2.2](https://arxiv.org/html/2405.04434)은 이 두 전략을 채택했고, [V3 §2.1.2](https://arxiv.org/html/2412.19437v2)도 계승하면서 Routing·부하 균형 방법을 바꿈.
후속 모델의 MLA·학습 전략까지 모두 이 논문에서 제안한 것은 아님.

**[저자의 주장]** 작은 Expert와 Shared 분리가 전문화 잠재력을 높여 파라미터·계산 효율을 개선함.
**[GPT의 정리]** 메모의 핵심은 **같은 양의 FFN을 더 잘게 선택하고, 공통 계산은 공유 경로로 모음**임.

한계도 함께 남김: 작은 Expert의 하드웨어 효율, Routing·분산 비용, 일부 객관식 과제의 약점이 있음.
145B 결과는 원문에서도 진행 중인 대규모 실험으로 다루며, 모든 규모·데이터에서 최적이라는 결론은 아님.

## 참고자료

- [원문·버전 이력](https://arxiv.org/abs/2401.06066) · [본문 v1](https://arxiv.org/html/2401.06066v1): §3 방법·식 (6)–(17), §4 검증·전문화 분석, §5 16B 설정·평가.
- [공식 코드·가중치](https://github.com/deepseek-ai/DeepSeek-MoE) · [16B 설정](https://huggingface.co/deepseek-ai/deepseek-moe-16b-base/blob/main/config.json) · [Expert·Router 구현](https://huggingface.co/deepseek-ai/deepseek-moe-16b-base/blob/main/modeling_deepseek.py).
- [제공한 메모](notes-original.md) · [제공한 Q&A](qa-original.md).
