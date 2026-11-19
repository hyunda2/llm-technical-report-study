GShard처럼 N개의 exper에서 top-K개를 활성화하는 architecture는, expert specialization에 어려움을 겪는다” — 여기서 expert specialization이란 각 expert가 non-overlapping and focused knowledge를 acquire하는 것.

- 즉 쉽게 말하면 “전문화”라고 하는 것이 기존에는 덜 됐다는걸 주 문제로 삼음.
- Deepseek V2, V3가 쓰는 MoE 구조가 여기서 나옴
- 왜일까? 두 가지 이유 1) expert 수가 적어서 2) “같은 지식”을 “각자 expert”가 학습해서 .
- 핵심 방법은 1) expert, 즉 FFN layer 하나를 더 쪼갬. m개로. 그리고 각 쪼갠 조각의 intermediate dimension을 1/m함. 대신 활성화되는 expert 수는 mK개로 늘림. 그 결과 고를 수 있는 expert 조합 수가 크게 늘어남. 라우팅 조합이 다양해지면 지식을 더 정밀하게 나눠 맡길 수 있다는 주장. 2) 공통 expert를 둠. 라우터와 관계없이 모든 토큰에 항상 켜지는 shared expert K_s개를 둠. 따라서 routed expert는 mK-K_s개만 활성화 됨.
- 추가로 expert 몇 개에만 토큰이 몰리는 routing collapse를 막는 expert-level balance loss와 여러 GPU에 나뉜 device level balance loss를 더함.
