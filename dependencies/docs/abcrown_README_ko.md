> 이 문서는 `alpha-beta-CROWN/README.md`(원문, 영어)의 한국어 번역본이다.
> 링크·코드 블록·BibTeX·개발자 명단 등은 원형을 유지하고 설명 본문만 번역했다.
> 원문: https://github.com/Verified-Intelligence/alpha-beta-CROWN

α,β-CROWN (alpha-beta-CROWN): 효율적인 Bound Propagation 기반의 빠르고 확장성 있는 신경망 검증기
======================

<p align="center">
<a href="https://abcrown.org/"><img src="https://www.huan-zhang.com/images/upload/alpha-beta-crown/logo_2022.png" width="36%"></a>
</p>

α,β-CROWN (alpha-beta-CROWN)은 효율적인 선형 bound propagation(선형 경계 전파) 프레임워크와
branch and bound(분기 한정)에 기반한 신경망 검증기다. **GPU**에서 효율적으로 가속할 수 있으며,
비교적 큰 합성곱 신경망(예: 수백만 개의 파라미터)까지 확장 가능하다. 또한 우리가 개발한 범용
**[auto\_LiRPA](http://github.com/Verified-Intelligence/auto_LiRPA) 라이브러리** 덕분에 폭넓은 신경망
아키텍처(예: **CNN**, **ResNet**, 다양한 활성화 함수)를 지원한다. α,β-CROWN은 적대적 공격
(adversarial attack)에 대해 증명 가능한 견고성 보장(provable robustness guarantee)을 제공할 수 있고,
제어 분야의 [Lyapunov 안정성](https://arxiv.org/pdf/2404.07956) 같은 신경망의 다른 일반 속성도 검증할 수 있다.

α,β-CROWN은 [VNN-COMP
2021](https://sites.google.com/view/vnn2021), [VNN-COMP
2022](https://sites.google.com/view/vnn2022), [VNN-COMP
2023](https://sites.google.com/view/vnn2023), [VNN-COMP 2024](https://sites.google.com/view/vnn2024),
[VNN-COMP 2025](https://sites.google.com/view/vnn2025) (국제 신경망 검증 경진대회, International
Verification of Neural Networks Competition)에서 **최고 총점으로 우승한 검증기**이며, 5년에 걸쳐
다양한 벤치마크에서 다른 많은 신경망 검증기를 앞섰다.
대회 결과의 자세한 내용은 [VNN-COMP 2021
슬라이드](https://docs.google.com/presentation/d/1oM3NqqU03EUqgQVc3bGK2ENgHa57u-W6Q63Vflkv000/edit#slide=id.ge4496ad360_14_21),
[리포트](https://arxiv.org/abs/2109.00498),
[VNN-COMP 2022 리포트](https://arxiv.org/pdf/2212.10376.pdf),
[VNN-COMP 2023 슬라이드](https://github.com/ChristopherBrix/vnncomp2023_results/blob/main/SCORING/slides.pdf) 및 [리포트](https://arxiv.org/abs/2312.16760),
[VNN-COMP 2024 슬라이드](https://docs.google.com/presentation/d/1RvZWeAdTfRC3bNtCqt84O6IIPoJBnF4jnsEvhTTxsPE/edit) 및 [리포트](https://www.arxiv.org/pdf/2412.19985), [VNN-COMP 2025 슬라이드](https://docs.google.com/presentation/d/1ep-hGGotgWQF6SA0JIpQ6nFqs2lXoyuLMM-bORzNvrQ/edit?slide=id.p#slide=id.p)에서 확인할 수 있다.

α,β-CROWN 팀은 UIUC의 [Huan Zhang 교수](https://huan-zhang.com/)가 만들고 이끌며, 여러 기관의
기여로 발전했다. **기여자 명단**은 [아래](#개발자-및-저작권)를 참고하라.
α,β-CROWN은 2018년부터 bound propagation 프레임워크를 구축해 온 일련의 논문에 담긴 신경망 검증
연구 성과를 결합한 것이다. 아래 [논문](#논문) 절을 참고하라.

소식 (2025 - )
----------------------
- α,β-CROWN은 이제 **새로운 Python API**를 제공한다. 사용자가 ONNX 모델을 수동으로 export하거나
  VNNLIB 스펙을 작성하거나 config 파일을 준비하지 **않고도** Python에서 검증기를 프로그래밍적으로
  실행할 수 있다. 잘 설계된 **기본 설정이 다양한 검증 시나리오를 자동으로 처리**하면서도, 모든
  옵션은 API를 통해 완전히 커스터마이즈할 수 있다. (**[API 문서](complete_verifier/docs/abcrown_api.md) 참고**).
- α,β-CROWN은 [VNN-COMP 2025](https://sites.google.com/view/vnn2025)의 우승자이며, 모든 [채점 벤치마크](https://github.com/VNN-COMP/vnncomp2025_results/blob/main/SCORING-SMALL-TOL/latex/main.pdf)에서 **1위**를 차지했다. (2025/08)
- Jacobian 연산자를 포함하는 계산 그래프의 bounding이 이제 더 많은 비선형 연산자(예: ```tanh```, ```sigmoid```)를
  지원하여, [연속시간 Lyapunov 안정성](https://github.com/Verified-Intelligence/Two-Stage_Neural_Controller_Training) 검증이 가능해졌다. (2025/12)
- Clip-and-Verify ([Zhou et al., NeurIPS 2025](https://openreview.net/pdf?id=HuSSR12Yot))는 선형 제약을
  효율적으로 처리하여 BaB 중에 다루는 하위 문제(subproblem) 수를 크게 줄일 수 있다. 여러 벤치마크에서
  일관되게 경계를 더 조인다(tighten). (2025/12)

지원 기능
----------------------

<p align="center">
<a href="https://arxiv.org/pdf/2103.06624.pdf"><img src="https://www.huan-zhang.com/images/upload/alpha-beta-crown/banner.png" width="100%"></a>
</p>

본 검증기는 다음의 핵심 알고리즘들로 구성된다:

* **CROWN** ([Zhang et al., 2018](https://arxiv.org/pdf/1811.00866.pdf)): 신경망을 위한 기본 선형 bound propagation 프레임워크.
* **auto_LiRPA** ([Xu et al. 2020](https://arxiv.org/pdf/2002.12920.pdf)): 일반 계산 그래프에 대한 선형 bound propagation.
* **α-CROWN** ([Xu et al., 2021](https://arxiv.org/pdf/2011.13824.pdf)): 그래디언트로 최적화된 bound propagation을 사용하는 불완전(incomplete) 검증.
* **β-CROWN** ([Wang et al., 2021](https://arxiv.org/pdf/2103.06624.pdf)): ReLU 신경망에 대해 bound propagation과 branch and bound를 결합한 완전(complete) 검증.
* **GenBaB** ([Shi et al., 2024](https://arxiv.org/pdf/2405.21063.pdf)): 일반 비선형 함수를 위한 branch and bound.
* **GCP-CROWN** ([Zhang et al., 2022](https://arxiv.org/pdf/2208.05740.pdf)): 일반 절단 평면(cutting plane) 제약을 적용하는 CROWN 계열 bound propagation.
* **BaB-Attack** ([Zhang et al., 2022](https://proceedings.mlr.press/v162/zhang22ae/zhang22ae.pdf)): 어려운 인스턴스를 다루기 위한 branch and bound 기반 적대적 공격.
* **MIP** ([Tjeng et al., 2017](https://arxiv.org/pdf/1711.07356.pdf)): 혼합 정수 계획법(느리지만 작은 모델에서는 유용할 수 있음).
* **INVPROP** ([Kotha et al., 2023](https://arxiv.org/pdf/2302.01404.pdf)): 모델 출력에 대한 제약으로 경계를 조이고, 신경망의 증명 가능한 preimage(원상)를 계산.
* **BICCOS** ([Zhou et al., 2024](https://openreview.net/pdf?id=FwhM1Zpyft)): GCP-CROWN의 MIP 기반 cut을 능가하는 효과적인 절단 평면 생성 방법.

α,β-CROWN의 bound propagation 엔진은 일반 계산 그래프에 대한 기호적 경계(symbolic bound)를 계산하기
위한 별도 라이브러리 **[auto_LiRPA](https://github.com/Verified-Intelligence/auto_LiRPA) ([Xu et al. 2020](https://arxiv.org/pdf/2002.12920.pdf))**로
구현되어 있다. 지원하는 신경망 아키텍처는 다음과 같다:

* 레이어: 완전 연결(FC), 합성곱(CNN), 풀링(average pool 및 max pool), 전치 합성곱(transposed convolution)
* 활성화 함수 또는 비선형 함수: ReLU, sigmoid, tanh, arctan, sin, cos, tan, gelu, pow, 곱셈(multiplication), 셀프 어텐션(self-attention)
* 잔차 연결(residual connection), Transformer, LSTM, 그 밖의 불규칙한 그래프

지원하는 검증 스펙(specification)은 다음과 같다:

* Lp 노름 섭동(perturbation) (p=1,2,무한대; 견고성 검증에서 자주 사용)
* VNNLIB 형식 입력 (VNN-COMP에서 사용되는, 최대 2계층의 AND/OR 절)
* 신경망 출력에 대한 임의의 선형 스펙 (선형 레이어로 추가 가능)

시작하는 데 도움이 되도록
[`complete_verifier/exp_configs`](/complete_verifier/exp_configs) 디렉터리에 많은 예제 설정을 제공한다:
* MNIST: MLP 및 CNN 모델 (입문용 소형 모델)
* CIFAR-10, CIFAR-100, TinyImageNet: 고차원 입력의 CNN 및 ResNet 모델
* ACASXu, NN4sys, ML4ACOPF 등 저차원 입력 모델

그 밖의 예제는 다른 저장소에서 확인할 수 있다:
* 이산시간 시스템용 신경망 제어기의 안정성 검증: [Verified-Intelligence/Lyapunov_Stable_NN_Controllers](https://github.com/Verified-Intelligence/Lyapunov_Stable_NN_Controllers), 연속시간 시스템: [Verified-Intelligence/Two-Stage_Neural_Controller_Training](https://github.com/Verified-Intelligence/Two-Stage_Neural_Controller_Training).
* 비-ReLU 비선형성과 고차원 입력을 가진 모델을 위한 branch-and-bound: [GenBaB](https://huggingface.co/datasets/zhouxingshi/GenBaB)

가장 적합한 예제를 찾으려면 [알고리즘 선택 가이드](/complete_verifier/docs/abcrown_usage.md#guide-on-algorithm-selection)를 참고하라.

설치 및 환경 구성
----------------------

α,β-CROWN은 Python 3.11과 PyTorch 2.8.0에서 테스트되었다(최신 버전도 동작할 수 있다).
conda 환경에 쉽게 설치할 수 있다. conda가 없다면 [miniconda](https://docs.conda.io/en/latest/miniconda.html)를
설치하면 된다.

[auto_LiRPA](https://github.com/Verified-Intelligence/auto_LiRPA) 서브모듈을 포함하여 검증기를 클론한다:
```bash
git clone --recursive https://github.com/Verified-Intelligence/alpha-beta-CROWN.git
```

의존성 버전이 고정된 [`environment.yaml`](complete_verifier/environment.yaml)로 conda 환경을
구성한다(CUDA>=12.8 필요):
```bash
# 필요하면 기존 환경을 제거한다.
conda deactivate; conda env remove --name alpha-beta-crown
# 모든 의존성을 alpha-beta-crown 환경에 설치한다
conda env create -f complete_verifier/environment.yaml --name alpha-beta-crown
# 환경을 활성화한다
conda activate alpha-beta-crown
```

또는 `pip`을 사용할 수도 있다(기존 환경에 α,β-CROWN을 추가하고 싶거나, 시스템이
[`environment.yaml`](complete_verifier/environment.yaml)과 호환되지 않는 경우).
시스템과 본 버전 요구사항에 맞는 PyTorch를 미리 설치해 두는 것을 강력히 권장한다
([PyTorch Get Started](https://pytorch.org/get-started) 참고).
그런 다음 아래를 실행하면 된다:
```bash
(cd auto_LiRPA; pip install -e .)
pip install -r complete_verifier/requirements.txt
```

MIP 기반 검증 알고리즘을 사용하지 않는 한, 대부분의 경우 Gurobi 라이선스는 *필요 없다*.
MIP 기반 검증 알고리즘(작은 모델에서만 실용적)을 사용하려면 `grbgetkey` 명령으로 Gurobi
라이선스를 설치해야 한다. 라이선스가 없더라도, 위 설치 과정에는 기본적으로 무료이며
제한된 라이선스가 포함되는데, 이는 비교적 작은 신경망에는 사실상 충분하다. GCP-CROWN
검증기를 사용하려면 IBM CPlex 솔버 설치가 필요하다. CPlex 솔버 설치 방법은
[VNN-COMP 벤치마크 안내](/complete_verifier/docs/vnn_comp.md#installation)에서 확인할 수 있다.

α,β-CROWN 검증기를 VNN-COMP 벤치마크에서 실행하고 싶다면(예: 새 검증기와 비교하기 위해)
[이 가이드](/complete_verifier/docs/vnn_comp.md)를 따르면 된다.

사용 방법
----------------------

검증기는 **[새로운 Python API](complete_verifier/docs/abcrown_api.md)**를 통하거나, 설정 파일을 사용하는
명령줄 인터페이스(CLI)를 통해 호출할 수 있다. API 사용법은 [API 문서](complete_verifier/docs/abcrown_api.md)를
참고하라. 명령줄 인터페이스의 경우, 검증기를 위한 통합 프런트엔드 `abcrown.py`를 제공한다.
검증기의 모든 파라미터는 `yaml` 설정 파일에 정의된다. 예를 들어 CIFAR-10 ResNet 신경망에 대해
견고성 검증을 실행하려면 다음과 같이 실행하면 된다:

```bash
conda activate alpha-beta-crown  # conda 환경 활성화
cd complete_verifier
python abcrown.py --config exp_configs/tutorial_examples/cifar_resnet_2b.yaml
```

가장 유용한 파라미터들에 대한 설명은 [이 예제 설정 파일](/complete_verifier/exp_configs/tutorial_examples/cifar_resnet_2b.yaml)에서
확인할 수 있다. 자세한 사용법과 튜토리얼 예제는 [사용 문서](/complete_verifier/docs/abcrown_usage.md)를
참고하라. 또한 [`complete_verifier/exp_configs`](/complete_verifier/exp_configs) 폴더에 다양한 예제를 제공한다.


논문
----------------------

본 검증기를 연구에 사용한다면 **부디 우리 논문을 인용해 주기 바란다**:
- **CROWN** ([Zhang
et al., 2018](https://arxiv.org/pdf/1811.00866.pdf)),
**auto_LiRPA** ([Xu et al., 2020](https://arxiv.org/pdf/2002.12920.pdf)),
**α-CROWN** ([Xu et al., 2021](https://arxiv.org/pdf/2011.13824.pdf)),
**β-CROWN** ([Wang et al., 2021](https://arxiv.org/pdf/2103.06624.pdf)),
**GenBaB** ([Shi et al. 2024](https://arxiv.org/pdf/2405.21063.pdf)),
**GCP-CROWN** ([Zhang et al., 2022](https://arxiv.org/pdf/2208.05740.pdf)),
**BICCOS** ([Zhou et al., NeurIPS 2024](https://openreview.net/pdf?id=FwhM1Zpyft)).
- 신경망 출력에 대한 제약을 사용한다면 **[Kotha et al., 2023](https://arxiv.org/pdf/2302.01404.pdf)**.
- 연구가 신경망 검증의 볼록 완화(convex relaxation)와 관련된다면 **[Salman et al., 2019](https://arxiv.org/pdf/1902.08722)**.
- branch-and-bound 기반 적대적 공격(반증기, falsifier)을 사용한다면 **[Zhang et al.
2022](https://proceedings.mlr.press/v162/zhang22ae/zhang22ae.pdf)**.
이 절 끝에 BibTeX 항목을 제공한다.

α,β-CROWN은 신경망 검증에 대한 우리의 지속적인 노력을 대표한다:

* **CROWN** ([Zhang et al. NeurIPS 2018](https://arxiv.org/pdf/1811.00866.pdf))은 매우 효율적인 bound propagation 기반 검증 알고리즘이다. CROWN은 선형 부등식을 신경망을 통해 역방향으로 전파하고, 선형 경계를 사용해 활성화 함수를 완화한다.

* **"볼록 완화 장벽(convex relaxation barrier)"** ([Salman et al., NeurIPS 2019](https://arxiv.org/pdf/1902.08722)) 논문은 ReLU 완화를 최적화하면 CROWN("greedy" 원시 공간 솔버로 지칭)이 선형 계획법(LP) 기반 검증기와 동일한 해에 도달할 수 있음을 결론짓는다.

* **auto_LiRPA** ([Xu et al., NeurIPS 2020](https://arxiv.org/pdf/2002.12920.pdf))은 CROWN을 일반 계산 그래프로 일반화한 것이며, 효율적인 GPU 구현인 [auto\_LiRPA](https://github.com/Verified-Intelligence/auto_LiRPA) 라이브러리도 제공한다.

* **α-CROWN**(최적화된 CROWN 또는 최적화된 LiRPA로도 불림)은 Fast-and-Complete 검증기([Xu et al., ICLR 2021](https://arxiv.org/pdf/2011.13824.pdf))에서 사용되며, 변수 α를 통해 CROWN의 중간 레이어 경계와 최종 레이어 경계를 함께 최적화한다. α-CROWN은 LP가 중간 레이어 경계를 저렴하게 조일 수 없기 때문에 일반적으로 LP보다 강력하다.

* **β-CROWN** ([Wang et al., NeurIPS 2021](https://arxiv.org/pdf/2103.06624.pdf))은 추가적인 최적화 가능 파라미터 β를 통해 branch and bound(BaB)의 ReLU 분할 제약을 CROWN bound propagation 절차에 통합한다. 효율적이고 GPU 가속된 bound propagation과 branch and bound의 결합은 강력하고 확장성 있는 신경망 검증기를 만들어낸다.

* **BaB-Attack** ([Zhang et al., ICML 2022](https://proceedings.mlr.press/v162/zhang22ae/zhang22ae.pdf))은 branch and bound에 기반한 강력한 반증기(적대적 공격)로, 그래디언트나 입력공간 탐색 기반 방법이 성공하지 못하는 어려운 인스턴스에서도 적대적 예제를 찾을 수 있다.

* **GCP-CROWN** ([Zhang et al., NeurIPS 2022](https://arxiv.org/pdf/2208.05740.pdf))은 GPU 가속되고 매우 효율적인 bound propagation 프레임워크에서 일반 절단 평면(cutting plane) 방법을 신경망 검증에 사용할 수 있게 한다. 절단 평면은 경계의 조임 정도를 크게 강화할 수 있다.

* **INVPROP** ([Kotha et al., NeurIPS 2023](https://arxiv.org/pdf/2302.01404.pdf))은 신경망 출력에 대한 제약을 다루어, 신경망의 preimage(원상)에 대한 조이고 증명 가능한 경계를 가능하게 한다. OOD 탐지, 신경망 제어 시스템의 역방향 도달성 분석, 견고성 검증을 위한 경계 조이기 등 여러 응용을 보였다.

* **BICCOS** ([Zhou et al., NeurIPS 2024](https://openreview.net/pdf?id=FwhM1Zpyft))은 branch-and-bound 중에 효과적인 절단 평면을 생성하여 검증 경계를 조인다. 절단 평면 생성 과정은 효율적이고 확장성이 있으며 MIP 솔버를 필요로 하지 않는다.

* **GenBaB** ([Shi et al., TACAS 2025](https://arxiv.org/pdf/2405.21063.pdf))은 일반 비선형 함수에 대한 branch-and-bound 기반 검증을 가능하게 하여, 비-ReLU 비선형성을 가진 신경망(예: Transformer) 검증에서 큰 개선을 이루고, 신경망 출력에 복잡한 비선형 함수를 포함하는 새로운 응용(예: [AC 최적 전력 흐름을 위한 ML](https://github.com/AI4OPT/ml4acopf_benchmark))을 가능하게 한다.

* **Clip-and-Verify** ([Zhou et al., NeurIPS 2025](https://openreview.net/pdf?id=HuSSR12Yot))은 선형 제약을 효율적으로 처리하여 BaB 중에 다루는 하위 문제 수를 크게 줄일 수 있다. 여러 벤치마크에서 일관되게 경계를 조이며, [증명 가능하게 안정적인 신경망 제어 시스템](https://github.com/Verified-Intelligence/Two-Stage_Neural_Controller_Training) 연구의 까다로운 검증 과제를 크게 가속한다.

```
@article{zhang2018efficient,
  title={Efficient Neural Network Robustness Certification with General Activation Functions},
  author={Zhang, Huan and Weng, Tsui-Wei and Chen, Pin-Yu and Hsieh, Cho-Jui and Daniel, Luca},
  journal={Advances in Neural Information Processing Systems},
  volume={31},
  pages={4939--4948},
  year={2018},
  url={https://arxiv.org/pdf/1811.00866.pdf}
}

@article{xu2020automatic,
  title={Automatic perturbation analysis for scalable certified robustness and beyond},
  author={Xu, Kaidi and Shi, Zhouxing and Zhang, Huan and Wang, Yihan and Chang, Kai-Wei and Huang, Minlie and Kailkhura, Bhavya and Lin, Xue and Hsieh, Cho-Jui},
  journal={Advances in Neural Information Processing Systems},
  volume={33},
  year={2020}
}

@article{salman2019convex,
  title={A Convex Relaxation Barrier to Tight Robustness Verification of Neural Networks},
  author={Salman, Hadi and Yang, Greg and Zhang, Huan and Hsieh, Cho-Jui and Zhang, Pengchuan},
  journal={Advances in Neural Information Processing Systems},
  volume={32},
  pages={9835--9846},
  year={2019}
}

@inproceedings{xu2021fast,
    title={{Fast and Complete}: Enabling Complete Neural Network Verification with Rapid and Massively Parallel Incomplete Verifiers},
    author={Kaidi Xu and Huan Zhang and Shiqi Wang and Yihan Wang and Suman Jana and Xue Lin and Cho-Jui Hsieh},
    booktitle={International Conference on Learning Representations},
    year={2021},
    url={https://openreview.net/forum?id=nVZtXBI6LNn}
}

@article{wang2021beta,
  title={{Beta-CROWN}: Efficient bound propagation with per-neuron split constraints for complete and incomplete neural network verification},
  author={Wang, Shiqi and Zhang, Huan and Xu, Kaidi and Lin, Xue and Jana, Suman and Hsieh, Cho-Jui and Kolter, J Zico},
  journal={Advances in Neural Information Processing Systems},
  volume={34},
  year={2021}
}

@InProceedings{zhang22babattack,
  title = 	 {A Branch and Bound Framework for Stronger Adversarial Attacks of {R}e{LU} Networks},
  author =       {Zhang, Huan and Wang, Shiqi and Xu, Kaidi and Wang, Yihan and Jana, Suman and Hsieh, Cho-Jui and Kolter, Zico},
  booktitle = 	 {Proceedings of the 39th International Conference on Machine Learning},
  volume = 	 {162},
  pages = 	 {26591--26604},
  year = 	 {2022},
}

@article{zhang2022general,
  title={General Cutting Planes for Bound-Propagation-Based Neural Network Verification},
  author={Zhang, Huan and Wang, Shiqi and Xu, Kaidi and Li, Linyi and Li, Bo and Jana, Suman and Hsieh, Cho-Jui and Kolter, J Zico},
  journal={Advances in Neural Information Processing Systems},
  year={2022}
}

@inproceedings{kotha2023provably,
 author = {Kotha, Suhas and Brix, Christopher and Kolter, J. Zico and Dvijotham, Krishnamurthy and Zhang, Huan},
 booktitle = {Advances in Neural Information Processing Systems},
 editor = {A. Oh and T. Neumann and A. Globerson and K. Saenko and M. Hardt and S. Levine},
 pages = {80270--80290},
 publisher = {Curran Associates, Inc.},
 title = {Provably Bounding Neural Network Preimages},
 url = {https://proceedings.neurips.cc/paper_files/paper/2023/file/fe061ec0ae03c5cf5b5323a2b9121bfd-Paper-Conference.pdf},
 volume = {36},
 year = {2023}
}

@inproceedings{zhou2024scalable,
  title={Scalable Neural Network Verification with Branch-and-bound Inferred Cutting Planes},
  author={Zhou, Duo and Brix, Christopher and Hanasusanto, Grani A and Zhang, Huan},
  booktitle={The Thirty-eighth Annual Conference on Neural Information Processing Systems},
  year={2024}
}

@inproceedings{shi2024genbab,
  title={Neural Network Verification with Branch-and-Bound for General Nonlinearities},
  author={Shi, Zhouxing and Jin, Qirui and Kolter, Zico and Jana, Suman and Hsieh, Cho-Jui and Zhang, Huan},
  booktitle={International Conference on Tools and Algorithms for the Construction and Analysis of Systems},
  year={2025}
}

@inproceedings{zhou2025clip,
  title={Clip-and-Verify: Linear Constraint-Driven Domain Clipping for Accelerating Neural Network Verification},
  author={Zhou, Duo and Chavez, Jorge and Chen, Hesun and Hanasusanto, Grani A and Zhang, Huan},
  booktitle={The Thirty-ninth Annual Conference on Neural Information Processing Systems},
  year={2025}
}
```

개발자 및 저작권
----------------------

팀 리더:
* 교수: Huan Zhang (huan@huan-zhang.com), UIUC
* 학생: Xiangru Zhong (xiangru4@illinois.edu), UIUC

현재 개발자 (\*는 VNN-COMP 2025 팀 멤버):
* \*Duo Zhou (duozhou2@illinois.edu), UIUC
* \*Keyi Shen (keyis2@illinois.edu), UIUC (졸업, 현재 Georgia Tech)
* \*Hesun Chen (hesunc2@illinois.edu), UIUC
* \*Haoyu Li (haoyuli5@illinois.edu), UIUC
* \*Ruize Gao (ruizeg2@illinois.edu), UIUC
* \*Hao Cheng (haoc539@illinois.edu), UIUC
* Zhouxing Shi (zhouxingshichn@gmail.com), UCLA/UC Riverside
* Lei Huang (leih5@illinois.edu), UIUC
* Taobo Liao (taobol2@illinois.edu), UIUC
* Jorge Chavez (jorgejc2@illinois.edu), UIUC

이전 개발자:
* Hongji Xu (hx84@duke.edu), Duke University (Huan Zhang 교수와 인턴)
* Christopher Brix (brix@cs.rwth-aachen.de), RWTH Aachen University
* Hao Chen (haoc8@illinois.edu), UIUC
* Keyu Lu (keyulu2@illinois.edu), UIUC
* Kaidi Xu (kx46@drexel.edu), Drexel University
* Sanil Chawla (schawla7@illinois.edu), UIUC
* Linyi Li (linyi2@illinois.edu), UIUC
* Zhuolin Yang (zhuolin5@illinois.edu), UIUC
* Zhuowen Yuan (realzhuowen@gmail.com), UIUC
* Qirui Jin (qiruijin@umich.edu), University of Michigan
* Shiqi Wang (sw3215@columbia.edu), Columbia University
* Yihan Wang (yihanwang@ucla.edu), UCLA
* Jinqi (Kathryn) Chen (jinqic@cs.cmu.edu), CMU

α,β-CROWN은 현재 미국 국립과학재단(NSF; award 2331967, 2525287), Schmidt Science의 AI2050 프로그램,
Georgia Tech의 Virtual Institute for Scientific Software(VISS), Toyota Research Institute(TRI)의 University
Research Program, 그리고 Mathworks 연구상의 부분적 지원을 받고 있다.

팀은 2021~2023년 동안 Zico Kolter 교수(zkolter@cs.cmu.edu), Cho-Jui Hsieh 교수(chohsieh@cs.ucla.edu),
Suman Jana 교수(suman@cs.columbia.edu), Bo Li 교수(lbo@illinois.edu), Xue Lin 교수(xue.lin@northeastern.edu)의
재정적·자문적 지원에 감사를 표한다.

본 라이브러리는 BSD 3-Clause 라이선스로 배포된다. 라이선스 사본은 [여기](LICENSE)에 포함되어 있다.
