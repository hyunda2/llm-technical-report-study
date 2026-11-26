# 04주차 — DeepSeek-V3

> **핵심:** 3주차 DeepSeekMoE(작은 Expert + Shared Expert)를 671B 규모로 키우면서, 추론 병목인 KV Cache는 MLA로 줄이고, 부하 균형은 보조 손실 대신 Router의 bias로 맞추고, 학습 신호는 MTP로 늘린 모델임.

- 논문: [DeepSeek-V3 Technical Report](https://arxiv.org/abs/2412.19437)
- 최초 공개 / 주요 수정: 2024-12-27 v1, 2025-02-18 v2. 이 글은 [v2 본문](https://arxiv.org/html/2412.19437v2) 기준임.
- Venue / Preprint: arXiv Technical Report. 정식 학회·학술지 채택 정보는 확인 필요.
- 저자·당시 소속: DeepSeek-AI. 개별 저자 목록은 원문 Appendix A에 있음.
- 공식 코드·가중치: [DeepSeek-V3](https://github.com/deepseek-ai/DeepSeek-V3) · [Base 가중치·설정](https://huggingface.co/deepseek-ai/DeepSeek-V3-Base).
- 이번 주 읽을 내용: GQA, MLA, KV Cache, MoE, Router, MTP.

> GQA는 읽기 항목이며, 배경·비교 개념과 V3의 실제 구조를 구분해 확인함. **V3는 GQA를 쓰지 않고 MLA를 씀.**

아직 필사·메모·Q&A가 없어 원문만으로 정리한 초안임. 아래 🔎는 모두 원문에 근거한 GPT 정리이며, 💭 내 생각과 스터디 Q&A는 읽은 뒤 해당 대목에 붙일 예정임.

## 1. 배경과 핵심 질문

Technical Report라 Gap→방법 구조보다 **“무엇을 바꿨고 왜 바꿨는가”**의 흐름으로 읽는 것이 맞음. 원문 §1이 꼽는 목표는 두 가지임.

| 목표 | 병목 | V3의 대응 | 원문 위치 |
| --- | --- | --- | --- |
| 추론 효율 | 긴 문맥에서 KV Cache 메모리 | MLA (V2에서 검증) | §2.1.1 |
| 학습 비용 | 큰 MoE의 계산·통신 | DeepSeekMoE (V2에서 검증) + FP8 + DualPipe | §2.1.2, §3 |
| 부하 균형과 성능의 충돌 | 보조 손실이 크면 성능이 떨어짐 | Auxiliary-Loss-Free 균형 (새로 도입) | §2.1.2 |
| 학습 신호 밀도 | 토큰당 다음 토큰 하나만 예측 | Multi-Token Prediction (새로 도입) | §2.2 |

🔎 즉 MLA·DeepSeekMoE는 **V2에서 가져온 것**, Aux-Loss-Free·MTP는 **V3에서 새로 넣은 것**임. 이 구분이 이번 주 읽기의 뼈대임.

모델 크기는 다음과 같음 (§4.2).

| 항목 | 값 |
| --- | --- |
| 전체 / 토큰당 활성 파라미터 | 671B / 37B |
| 층 수 / Hidden 차원 `d` | 61 / 7,168 |
| Attention | MLA, Head 128개, Head 차원 128 |
| FFN | 처음 3층은 Dense, 나머지 58층은 MoE |
| MoE 층 하나 | Shared 1 + Routed 256, 토큰당 Routed 8개 선택, Expert 중간 너비 2,048 |
| 학습 데이터 | 14.8T 토큰 |
| 문맥 길이 | 4K로 사전학습 → YaRN으로 32K → 128K 확장 |

## 2. KV Cache — 왜 Attention 구조를 바꾸나?

### KV Cache란?

🔎 생성(Decoding) 단계에서는 토큰을 하나씩 만듦. 새 토큰의 Query는 **이전 모든 토큰의 Key·Value**와 Attention을 계산해야 하는데, 매번 처음부터 다시 계산하면 낭비이므로 이미 계산한 K·V를 저장해 둠. 이것이 KV Cache임.

토큰 하나·층 하나당 저장하는 원소 수는 표준 Multi-Head Attention(MHA)에서 다음과 같음.

```math
\text{KV per token per layer}=2\,n_h\,d_h
```

`2`는 K와 V, `n_h`는 Head 수, `d_h`는 Head 차원임. 문맥 길이 `L`, 층 수 `l`, 배치 `B`를 곱하면 전체 크기가 됨. 파라미터 수와 달리 **문맥이 길어질수록, 동시에 서빙하는 요청이 많을수록 선형으로 커짐**. 긴 문맥 추론에서 GPU 메모리를 잡아먹는 주범임.

### GQA — 비교 대상

🔎 KV Cache를 줄이는 기존 방법은 **K·V Head를 줄이는 것**임.

| 방식 | Query Head | K·V Head | 토큰·층당 KV 원소 |
| --- | ---: | ---: | --- |
| MHA | n_h | n_h | 2·n_h·d_h |
| GQA (그룹 g개) | n_h | g | 2·g·d_h |
| MQA | n_h | 1 | 2·d_h |

GQA는 Query Head 여러 개가 K·V Head 하나를 나눠 씀. 예를 들어 Query 128개를 8그룹으로 묶으면 그룹 안 16개 Query Head가 같은 K·V를 봄. 캐시는 1/16로 줄지만 **Head마다 다른 K·V를 볼 자유도도 줄어듦**.

DeepSeek-V2 논문은 이 트레이드오프를 문제 삼았음: V2 Appendix D.1의 7B Dense 비교에서 GQA·MQA는 MHA보다 성능이 낮았다고 보고함. 그래서 **“캐시는 GQA만큼 작게, 표현력은 MHA 이상으로”**를 목표로 MLA를 설계함.

근거: [V2 §2.1·Appendix D](https://arxiv.org/abs/2405.04434).

## 3. MLA — K·V를 저차원 Latent 하나로 압축

### 3.1 기본 아이디어

🔎 MLA는 Head별 K·V를 저장하는 대신 **토큰마다 작은 벡터 `c` 하나만 저장**하고, 필요할 때 거기서 Head별 K·V를 복원함. 원문 식 (1)–(5)임.

```math
\begin{aligned}
c_t^{KV} &= W^{DKV} h_t &&\in\mathbb{R}^{d_c},\ d_c=512\\
k_t^{C} &= W^{UK} c_t^{KV} &&\text{(Head별 Key로 Up-projection)}\\
v_t^{C} &= W^{UV} c_t^{KV} &&\text{(Head별 Value로 Up-projection)}\\
k_t^{R} &= \operatorname{RoPE}(W^{KR} h_t) &&\in\mathbb{R}^{d_h^R},\ d_h^R=64\\
k_{t,i} &= [\,k_{t,i}^{C};\ k_t^{R}\,]
\end{aligned}
```

- `D`는 Down(압축), `U`는 Up(복원)을 뜻함.
- **캐시에 저장하는 것은 `c_t^KV`(512)와 `k_t^R`(64)뿐**임. `k^C`, `v^C`는 저장하지 않음.
- Query도 `d_c'=1536`차원으로 압축했다가 복원함 (식 (6)–(9)). 이는 KV Cache가 아니라 **학습 중 Activation 메모리**를 줄이기 위한 것임.

### 3.2 얼마나 줄어드나 — 계산 예시

🔎 V3 설정(`n_h=128`, `d_h=128`, 61층)에 대입한 GPT 계산임. MHA·GQA는 같은 Head 설정을 가정한 가상의 비교 대상임.

| 방식 | 토큰·층당 원소 | MLA 대비 | 128K 문맥 1개, BF16, 61층 |
| --- | ---: | ---: | ---: |
| MHA | 2·128·128 = 32,768 | 약 57배 | 약 488 GiB |
| GQA 8그룹 | 2·8·128 = 2,048 | 약 3.6배 | 약 30.5 GiB |
| MLA | 512 + 64 = 576 | 1 | 약 8.6 GiB |

```math
576\times 61\ \text{layers}\times 2\ \text{bytes}\approx 68.6\ \text{KiB/token},\qquad
68.6\ \text{KiB}\times 131{,}072\approx 8.6\ \text{GiB}
```

V2 논문은 이 크기를 **그룹 2.25개짜리 GQA와 같은 수준**이라고 표현함 (`(d_c+d_h^R)=4.5·d_h`이므로 `2·g·d_h=4.5·d_h → g=2.25`). 그런데 복원 후에는 Head 128개가 각자 다른 K·V를 가지므로, GQA처럼 Head끼리 K·V를 강제로 공유하지 않음.

> 🔎 **주의:** 실제 서빙 시 캐시 정밀도(FP8 등)·배치·Prefill/Decode 분리에 따라 실제 메모리는 달라짐. 위 표는 구조에 따른 상대 크기를 보기 위한 계산임.

### 3.3 복원하면 계산이 늘지 않나? — Weight Absorption

🔎 매 스텝 `c`에서 128개 Head의 K·V를 복원하면 계산이 커 보임. 그런데 선형대수로 피할 수 있음.

```math
q_i^{\top}k_{j,i}^{C}=q_i^{\top}\big(W_i^{UK}c_j\big)=\big(W_i^{UK\top}q_i\big)^{\top}c_j
```

`W^UK`를 Query 쪽에 미리 곱해 두면 Key를 복원하지 않고 **Latent `c`와 바로 내적**할 수 있음. 마찬가지로 `W^UV`는 출력 행렬 `W^O`에 흡수됨. 그래서 추론 시 K·V를 실제로 펼치지 않아도 됨.

### 3.4 왜 RoPE는 따로 떼어내나? — Decoupled RoPE

🔎 RoPE는 위치에 따라 달라지는 회전 행렬 `R_pos`를 Q·K에 곱함. 만약 압축된 Key에 RoPE를 적용하면 다음처럼 `W^UK`와 Query 사이에 위치마다 다른 행렬이 끼어 위의 흡수가 불가능해짐.

```math
q^{\top}R_m^{\top}R_n W^{UK}c_n \quad\to\quad R_n\text{이 }n\text{마다 달라 }W^{UK}\text{를 미리 합칠 수 없음}
```

그래서 MLA는 Key를 두 부분으로 나눔.

| 부분 | 차원 | RoPE | 캐시 | 역할 |
| --- | ---: | --- | --- | --- |
| `k^C` (Content) | Head당 128 | 없음 | `c`로 대신 저장 | 내용 매칭, 흡수 가능 |
| `k^R` (Rope) | 64, **모든 Head 공유** | 적용 | 그대로 저장 | 위치 정보 |

Attention 점수는 두 부분의 내적 합이며, 스케일은 `sqrt(d_h + d_h^R)=sqrt(192)`임 (식 (10)).

```mermaid
flowchart LR
    H["h_t (7168)"] --> DKV["W_DKV: 압축"]
    DKV --> C["c_t KV (512) — 캐시"]
    H --> KR["W_KR + RoPE"]
    KR --> R["k_t R (64) — 캐시, Head 공유"]
    C --> UK["W_UK: Head별 Key 내용"]
    C --> UV["W_UV: Head별 Value"]
    UK --> K["k_t,i = 내용 ⊕ 위치"]
    R --> K
```

근거: [§2.1.1·Figure 2](https://arxiv.org/html/2412.19437v2), 설계 동기는 [V2 §2.1.2–2.1.3](https://arxiv.org/abs/2405.04434).

## 4. MoE — 3주차 DeepSeekMoE를 그대로 키움

🔎 FFN 구조는 3주차와 같은 원리임. 식 (12)는 다음과 같음.

```math
h_t'=u_t+\sum_{i=1}^{N_s}\operatorname{FFN}_i^{(s)}(u_t)+\sum_{i=1}^{N_r}g_{i,t}\,\operatorname{FFN}_i^{(r)}(u_t)
```

| 항목 | 3주차 DeepSeekMoE 16B | DeepSeek-V3 |
| --- | --- | --- |
| Shared / Routed | 2 / 64 | 1 / 256 |
| 토큰당 Routed 선택 | 6 | 8 |
| 선택 가능한 Routed 조합 | C(64,6) ≈ 7,500만 | C(256,8) ≈ 4.1 × 10^14 |
| Dense FFN 층 | 첫 1층 | 첫 3층 |

### 활성 37B는 어디서 오나? — GPT 계산

🔎 [공식 config](https://huggingface.co/deepseek-ai/DeepSeek-V3-Base/blob/main/config.json) 값(`moe_intermediate_size=2048`, Dense `intermediate_size=18432`, vocab 129,280)으로 대략 나눠 본 것임. SwiGLU라 Expert 하나는 `3 × 7168 × 2048 ≈ 44M`개임.

| 구성 | 전체 | 토큰당 활성 |
| --- | ---: | ---: |
| Routed Expert (256개 × 58층) | 약 654B | 8개 × 58층 ≈ 20.4B |
| Shared Expert (1개 × 58층) | 약 2.6B | 약 2.6B |
| MLA (61층) | 약 11.4B | 약 11.4B |
| Dense FFN (3층) | 약 1.2B | 약 1.2B |
| Embedding + Output Head | 약 1.9B | 약 1.9B |
| **합계** | **약 671B** | **약 37B** |

파라미터의 97%가 Routed Expert에 있지만, 토큰당 계산에서는 Attention 비중도 큼. HF 가중치는 MTP 모듈 14B를 더해 685B로 표기됨.

## 5. Router — 무엇이 V2에서 바뀌었나

### 5.1 Softmax → Sigmoid + 선택 후 정규화

🔎 식 (13)–(15)임.

```math
s_{i,t}=\operatorname{Sigmoid}(u_t^{\top}e_i),\qquad
g'_{i,t}=\begin{cases}s_{i,t}, & s_{i,t}\in\operatorname{Topk}(\{s_{j,t}\},K_r)\\0,&\text{otherwise}\end{cases},\qquad
g_{i,t}=\frac{g'_{i,t}}{\sum_j g'_{j,t}}
```

| | DeepSeekMoE / V2 | V3 |
| --- | --- | --- |
| 점수 함수 | Softmax (Expert 전체 합 1) | Sigmoid (Expert별 독립 0~1) |
| Gate 정규화 | 선택 후 재정규화 안 함 | 선택된 8개 안에서 합 1로 정규화 |

🔎 3주차에서 DeepSeekMoE 16B는 `norm_topk_prob: false`라 확인했고, 2주차 Mixtral은 선택한 둘 안에서 Softmax를 했음. V3는 **Sigmoid로 점수를 매긴 뒤 Mixtral처럼 선택된 것끼리 정규화**하는 셈임. 256개처럼 Expert가 많으면 Softmax 점수는 하나하나가 매우 작아지는데, Sigmoid는 Expert끼리 점수를 나눠 갖지 않음. 다만 원문은 Sigmoid로 바꾼 이유를 따로 길게 설명하지 않으므로 이는 GPT 해석임.

### 5.2 Auxiliary-Loss-Free Load Balancing — 이번 주의 핵심 신기술

🔎 1주차 Switch부터 부하 균형은 보조 손실(Aux Loss)로 맞췄음. 문제는 **손실이 크면 Router가 “좋은 Expert”보다 “덜 바쁜 Expert”를 고르도록 Gradient가 섞여 성능이 떨어짐**. V3는 이 신호를 Gradient에서 빼 버림.

```math
g'_{i,t}=\begin{cases}s_{i,t}, & s_{i,t}+b_i\in\operatorname{Topk}(\{s_{j,t}+b_j\},K_r)\\0,&\text{otherwise}\end{cases}
```

- Expert마다 bias `b_i`를 두고 **Top-K를 고를 때만** 점수에 더함.
- **Gate 값(출력에 곱하는 가중치)은 원래 `s_{i,t}`를 씀.** bias는 선택에만 개입하고 출력 크기에는 개입하지 않음.
- 매 학습 스텝 끝에 배치 전체의 Expert 부하를 보고, 과부하 Expert는 `b_i -= γ`, 저부하 Expert는 `b_i += γ`. `γ`는 Bias Update Speed임.
- `b_i`는 Gradient로 학습하지 않음. 일종의 **피드백 제어기**임.

🔎 예시: Expert 7이 이번 배치에 너무 많이 뽑혔으면 `b_7`이 0.001 내려감. 다음 스텝부터 Expert 7은 점수가 조금 더 높아야 Top-8에 들어감. 그래도 일단 뽑히면 출력에는 원래 점수 `s_7`이 곱해짐.

설정값: `γ=0.001` (처음 14.3T 토큰), 마지막 500B 토큰에서는 `γ=0`으로 고정 (§4.2).

### 5.3 그래도 남긴 Sequence-wise 보조 손실

🔎 bias는 **배치 단위** 균형만 보므로 한 시퀀스 안에서 극단적으로 쏠리는 것은 막지 못함. 그래서 아주 작은 보조 손실을 남김 (식 (17)–(20)).

```math
\mathcal{L}_{\mathrm{Bal}}=\alpha\sum_{i=1}^{N_r}f_iP_i,\qquad
f_i=\frac{N_r}{K_rT}\sum_{t=1}^{T}\mathbf{1}[i\in\operatorname{Topk}],\qquad
P_i=\frac{1}{T}\sum_{t=1}^{T}\frac{s_{i,t}}{\sum_j s_{j,t}}
```

3주차 식과 형태는 같지만 `T`가 **한 시퀀스의 토큰 수**이고, Sigmoid 점수를 합 1로 정규화한 `s'`를 씀. `α=0.0001`로 매우 작게 둬 “극단적 불균형만 막는” 용도임.

### 5.4 Node-Limited Routing과 Token Drop 없음

🔎 Expert는 8개 노드(64-way Expert Parallelism)에 나뉘어 있음. 노드 간 InfiniBand(50 GB/s)는 노드 안 NVLink(160 GB/s)보다 약 3.2배 느림. 그래서 **각 토큰은 최대 4개 노드의 Expert에만** 보내짐. 노드별로 상위 `K_r/M=2`개 점수 합이 높은 노드 4개를 먼저 고른 뒤 그 안에서 Top-8을 고름.

균형이 잘 맞으므로 1주차 Switch의 Capacity Factor·Token Drop을 **학습과 추론 모두에서 쓰지 않음** (§2.1.2).

### 5.5 실험: 보조 손실 vs Aux-Loss-Free

**Table 5:** 같은 데이터·구조에서 보조 손실만 제거하고 bias 방식으로 교체한 비교임. Small은 15.7B 전체 / 2.4B 활성 / 1.33T 토큰, Large는 228.7B 전체 / 20.9B 활성 / 578B 토큰임. 두 기준 모델 모두 이미 Sigmoid + Top-K 정규화를 씀.

| 지표·조건 | Small Aux-Loss | Small Aux-Free | Large Aux-Loss | Large Aux-Free |
| --- | ---: | ---: | ---: | ---: |
| Pile-test BPB ↓ | 0.727 | 0.724 | 0.656 | 0.652 |
| BBH EM, 3-shot | 37.3 | 39.3 | 66.7 | 67.9 |
| MMLU EM, 5-shot | 51.0 | 51.8 | 68.3 | 67.2 |
| HumanEval Pass@1, 0-shot | 22.0 | 22.6 | 40.2 | 46.3 |
| GSM8K EM, 8-shot | 27.1 | 29.6 | 70.7 | 74.5 |

대부분 지표에서 좋아지지만 Large의 MMLU처럼 떨어진 항목도 있음.

🔎 **왜 좋아지나 — §4.5.3의 해석:** 핵심 차이는 균형을 강제하는 **범위**임. Sequence-wise 손실은 시퀀스마다 균형을 강요하지만, bias 방식은 배치 전체만 맞추면 되므로 특정 도메인 시퀀스에서 특정 Expert가 많이 쓰이는 것을 허용함. 실제로 저자는 **Batch-wise 보조 손실**도 비슷한 성능을 낸다고 보고함 (1B MoE 검증 손실: Sequence-wise 2.258, Aux-Free 2.253, Batch-wise 2.253). 즉 이득의 상당 부분은 “손실을 없앤 것” 자체보다 **균형 범위를 넓힌 것**에서 온다는 해석임. Appendix C는 Aux-Free 모델에서 도메인별 Expert 특화 패턴이 더 뚜렷하다고 보여 줌.

근거: [§2.1.2·§4.5.2·§4.5.3·Appendix C](https://arxiv.org/html/2412.19437v2), bias 방법 원논문 [Wang et al., 2024](https://arxiv.org/abs/2408.15664).

## 6. MTP — 한 위치에서 여러 토큰 예측

### 6.1 왜?

원문이 든 이유는 두 가지임 (§2.2).

1. **학습 신호가 조밀해짐:** 같은 데이터에서 위치마다 예측 목표가 하나 더 생겨 데이터 효율이 좋아질 수 있음.
2. **미래를 내다본 표현:** 다음 다음 토큰까지 맞히려면 현재 표현이 더 앞을 계획해야 함.

🔎 둘 다 저자의 가설이며, 효과는 아래 Ablation으로 간접 확인함.

### 6.2 구조 — 병렬이 아니라 순차

🔎 [Gloeckle et al., 2024](https://arxiv.org/abs/2404.19737)는 독립된 Head로 여러 미래 토큰을 **병렬** 예측함. V3는 **모듈을 순차로 연결해 인과 관계(Causal Chain)를 유지**함. k번째 모듈은 다음과 같음 (식 (21)–(23)).

```math
\begin{aligned}
h_i'^{\,k}&=M_k\big[\operatorname{RMSNorm}(h_i^{k-1});\ \operatorname{RMSNorm}(\operatorname{Emb}(t_{i+k}))\big]\\
h_{1:T-k}^{k}&=\operatorname{TRM}_k\big(h_{1:T-k}'^{\,k}\big)\\
P_{i+k+1}^{k}&=\operatorname{OutHead}(h_i^{k})
\end{aligned}
```

🔎 풀어 쓰면, 위치 `i`의 메인 모델 표현에 **실제 정답 토큰 `t_{i+1}`의 임베딩**을 붙여 Transformer 블록 하나에 통과시킨 뒤 `t_{i+2}`를 예측함. Embedding과 Output Head는 메인 모델과 공유함.

```mermaid
flowchart LR
    T["입력 t1…tn"] --> Main["메인 모델 (61층)"]
    Main --> P1["OutHead → t_i+1 예측 (기본 Loss)"]
    Main --> Cat["h_i ⊕ Emb(t_i+1)"]
    E["공유 Embedding"] --> Cat
    Cat --> M1["MTP 모듈: 투영 M + Transformer 1층"]
    M1 --> P2["공유 OutHead → t_i+2 예측 (MTP Loss)"]
```

손실은 깊이별 Cross-Entropy 평균에 `λ`를 곱해 기본 손실에 더함.

```math
\mathcal{L}_{\mathrm{MTP}}=\frac{\lambda}{D}\sum_{k=1}^{D}\mathcal{L}_{\mathrm{MTP}}^{k}
```

V3 설정은 `D=1`(추가로 1개 토큰만 예측), `λ=0.3` (처음 10T 토큰) → `0.1` (나머지 4.8T 토큰)임.

### 6.3 추론에서는?

- **버려도 됨:** MTP는 메인 모델 성능을 높이려는 학습 목표이므로 추론 때 모듈을 떼어내면 일반 모델과 똑같이 동작함.
- **Speculative Decoding에 재사용:** MTP 모듈이 다음 다음 토큰을 초안으로 제시하고 메인 모델이 검증함. 두 번째 토큰 수락률은 **85–90%**, 생성 속도 **1.8배 TPS**로 보고함 (§5.4.3).

### 6.4 실험: MTP Ablation

**Table 4:** 같은 데이터·구조에 깊이 1의 MTP만 추가하고, **추론 시 MTP 모듈을 버려** 추론 비용을 동일하게 맞춘 비교임. Small은 15.7B / 2.4B 활성 / 1.33T 토큰, Large는 228.7B / 20.9B 활성 / 540B 토큰임.

| 지표·조건 | Small Base | Small +MTP | Large Base | Large +MTP |
| --- | ---: | ---: | ---: | ---: |
| Pile-test BPB ↓ | 0.729 | 0.729 | 0.658 | 0.657 |
| MMLU EM, 5-shot | 50.0 | 53.3 | 67.5 | 66.6 |
| HumanEval Pass@1, 0-shot | 20.7 | 26.8 | 44.5 | 53.7 |
| GSM8K EM, 8-shot | 25.4 | 31.4 | 72.3 | 74.0 |
| MATH EM, 4-shot | 10.7 | 12.6 | 38.6 | 39.8 |

🔎 BPB(언어모델링 손실)는 거의 그대로인데 코드·수학 생성 지표가 크게 오름. 미래 토큰 예측이 코드처럼 구조가 긴 출력에 도움이 된다는 해석과 맞지만, Large의 MMLU처럼 떨어진 항목도 있어 모든 과제에 일관된 이득은 아님.

근거: [§2.2·Figure 3·§4.5.1·§5.4.3](https://arxiv.org/html/2412.19437v2).

## 7. 학습 인프라·후속 학습 — 짧게

이번 주 읽기 항목은 아니지만 V3가 “싸게 학습했다”로 유명해진 이유라 요약만 남김.

| 항목 | 내용 | 원문 |
| --- | --- | --- |
| FP8 혼합 정밀도 | 대부분 GEMM을 FP8로 계산. Activation은 1×128 Tile, 가중치는 128×128 Block 단위로 스케일링하고, 128개 원소마다 CUDA Core에서 FP32로 누적해 정밀도 손실을 줄임 | §3.3 |
| DualPipe | Forward·Backward의 계산과 MoE All-to-All 통신을 겹쳐 Pipeline Bubble과 통신 대기를 줄임 | §3.2.1 |
| 통신 커널 | Node-Limited Routing에 맞춘 IB→NVLink 2단계 전송. GPU의 SM 20개만 통신에 사용 | §3.2.2 |
| 학습 비용 | H800 2,048장. 사전학습 2,664K + 문맥 확장 119K + 후속 학습 5K = **2.788M GPU시간**. 시간당 2달러 가정 시 약 557만 달러 | §1, Table 1 |
| 안정성 | 학습 내내 복구 불가능한 Loss Spike나 Rollback이 없었다고 보고 | §1 |
| 후속 학습 | 150만 건 SFT, DeepSeek-R1 계열에서 추론 능력 증류, GRPO 강화학습 | §5 |

> 🔎 **비용 수치 주의:** 557만 달러는 **최종 학습 실행의 GPU 대여 환산 비용**임. 원문도 이전 연구와 아키텍처·알고리즘·데이터 Ablation 비용은 포함하지 않는다고 명시함. GRPO는 8주차 DeepSeek-R1에서 자세히 다룸.

## 8. 결과 — 대표 수치

**Table 6:** Chat 모델 비교, 출력 길이 8K 제한 조건임.

| 지표 | DeepSeek-V3 | Claude-3.5-Sonnet-1022 | GPT-4o-0513 | LLaMA-3.1 405B Inst. |
| --- | ---: | ---: | ---: | ---: |
| MMLU-Pro EM | 75.9 | 78.0 | 72.6 | 73.3 |
| GPQA-Diamond Pass@1 | 59.1 | 65.0 | 49.9 | 51.1 |
| MATH-500 EM | 90.2 | 78.3 | 74.6 | 73.8 |
| AIME 2024 Pass@1 | 39.2 | 16.0 | 9.3 | 23.3 |
| Codeforces Percentile | 51.6 | 20.3 | 23.6 | 25.3 |
| SWE-bench Verified Resolved | 42.0 | 50.8 | 38.8 | 24.5 |

🔎 수학·경쟁 코딩에서 크게 앞서고, 지식(GPQA)·엔지니어링(SWE-bench)은 Claude-3.5-Sonnet보다 낮음. 수학·코드 강세에는 R1 증류 효과가 섞여 있으므로 **아키텍처만의 효과로 읽으면 안 됨**. 원문 §5.4.1도 증류가 응답 길이를 늘린다는 트레이드오프를 언급함.

## 9. 결론·한계와 이전 연구 비교

| 1주차 Switch | 2주차 Mixtral | 3주차 DeepSeekMoE | 4주차 DeepSeek-V3 |
| --- | --- | --- | --- |
| Top-1 + Aux Loss + Capacity | Top-2 + 선택 후 Softmax | 작은 Expert + Shared, Softmax 점수 | Sigmoid + 선택 후 정규화 |
| Token Drop 있음 | 원문에서 다루지 않음 | 학습 중 Drop 없음 | 학습·추론 모두 Drop 없음 |
| Aux Loss로 균형 | Aux Loss로 균형 | Expert·Device 두 단계 Aux Loss | bias 피드백 + 아주 작은 Sequence Loss |
| MHA | GQA (KV Head 8개) | MHA | MLA |
| 다음 토큰 예측 | 다음 토큰 예측 | 다음 토큰 예측 | + MTP |

**[저자의 주장]** MLA·DeepSeekMoE·Aux-Loss-Free·MTP와 FP8·통신 최적화를 함께 설계해, 2.788M GPU시간으로 당시 최강 오픈소스 모델이자 주요 폐쇄형 모델에 견줄 성능을 얻음.

**[원문이 밝힌 한계, §6]** 효율적 추론을 위한 권장 배포 단위가 커서 작은 팀에는 부담임. End-to-end 생성 속도는 V2의 2배를 넘었지만 더 개선할 여지가 있음.

**[GPT의 비판적 정리]**
- Aux-Loss-Free·MTP의 Ablation은 최대 228.7B·약 0.5T 토큰 규모이며 671B·14.8T에서 직접 비교한 것은 아님.
- §4.5.3에 따르면 이득의 상당 부분은 “균형 범위를 배치로 넓힌 것”이라, Aux-Loss-Free만의 고유 효과로 단정하기는 어려움.
- MLA는 캐시를 크게 줄이지만 Latent 압축·Decoupled RoPE 때문에 구현이 복잡하고, Weight Absorption을 쓰려면 전용 커널이 필요함.
- 7주차 DeepSeek-V4.1-Flash의 KV Cache Compression과 연결해 볼 지점임.

## 참고자료

- [원문·버전 이력](https://arxiv.org/abs/2412.19437) · [본문 v2](https://arxiv.org/html/2412.19437v2): §2.1.1 MLA 식 (1)–(11), §2.1.2 MoE·Router 식 (12)–(20), §2.2 MTP 식 (21)–(25), §3 인프라, §4.5 Ablation, §5 후속 학습·평가.
- [공식 코드](https://github.com/deepseek-ai/DeepSeek-V3) · [Base 가중치](https://huggingface.co/deepseek-ai/DeepSeek-V3-Base) · [config](https://huggingface.co/deepseek-ai/DeepSeek-V3-Base/blob/main/config.json).
- [DeepSeek-V2](https://arxiv.org/abs/2405.04434): MLA 설계 동기, MHA·GQA·MQA 비교(Appendix D).
- [Auxiliary-Loss-Free Load Balancing (Wang et al., 2024)](https://arxiv.org/abs/2408.15664) · [Multi-Token Prediction (Gloeckle et al., 2024)](https://arxiv.org/abs/2404.19737) · [GQA (Ainslie et al., 2023)](https://arxiv.org/abs/2305.13245).
- 이전 주차: [1주차 Switch](../week-01/README.md) · [2주차 Mixtral](../week-02/README.md) · [3주차 DeepSeekMoE](../week-03/README.md).
