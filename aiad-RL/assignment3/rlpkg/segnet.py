"""학습형 픽셀 분류(semantic segmentation) 모델: 구조 정의와 추론.

제출 코드에 들어가는 파일이다.
- env/를 import하거나 읽지 않는다. 입력은 카메라 RGB 한 장뿐이다.
- stdout에 아무것도 출력하지 않는다(stdout은 제어값 JSON 전용).

입력: rgb uint8 (180, 320, 3)
출력: 클래스 번호 uint8 (180, 320). 번호는 CLASSES 순서다.
"""
import os
import sys

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# 클래스 순서는 학습 데이터 라벨과 가중치에 묶여 있다. 바꾸면 다시 학습해야 한다.
CLASSES = (
    "sky",           # 0 하늘(배경)
    "grass",         # 1 잔디
    "road",          # 2 노면
    "lane_marking",  # 3 흰 차선 표시(가장자리 실선, 중앙 점선)
    "stop_line",     # 4 정지선
    "start_line",    # 5 출발선 체크무늬
    "vehicle",       # 6 방해 차량(오토바이 포함)
    "signal_red",    # 7 신호등 패널 빨강
    "signal_green",  # 8 신호등 패널 초록
    "structure",     # 9 신호등 기둥·하우징, 가로등
)
NUM_CLASSES = len(CLASSES)
CLASS_INDEX = {name: index for index, name in enumerate(CLASSES)}
IMAGE_HEIGHT, IMAGE_WIDTH = 180, 320


def _conv_bn(cin, cout, stride=1, dilation=1):
    return nn.Sequential(
        nn.Conv2d(cin, cout, 3, stride, padding=dilation, dilation=dilation, bias=False),
        nn.BatchNorm2d(cout),
        nn.ReLU(inplace=True),
    )


class _Residual(nn.Module):
    def __init__(self, channels, dilation=1):
        super().__init__()
        self.first = _conv_bn(channels, channels, dilation=dilation)
        self.second = nn.Sequential(
            nn.Conv2d(channels, channels, 3, 1, padding=dilation, dilation=dilation, bias=False),
            nn.BatchNorm2d(channels),
        )

    def forward(self, x):
        return F.relu(x + self.second(self.first(x)), inplace=True)


def _up_to(x, reference):
    return F.interpolate(x, size=reference.shape[-2:], mode="bilinear", align_corners=False)


class SegNet(nn.Module):
    """작은 U-Net 계열. 원해상도 경로를 남겨 먼 차선처럼 얇은 물체를 살린다."""

    def __init__(self, num_classes=NUM_CLASSES, widths=(16, 32, 64, 96, 128)):
        super().__init__()
        c0, c1, c2, c3, c4 = widths
        self.full = _conv_bn(3, c0)                                                     # 1/1
        self.down1 = nn.Sequential(_conv_bn(c0, c1, 2), _Residual(c1))                  # 1/2
        self.down2 = nn.Sequential(_conv_bn(c1, c2, 2), _Residual(c2), _Residual(c2))   # 1/4
        self.down3 = nn.Sequential(_conv_bn(c2, c3, 2), _Residual(c3), _Residual(c3, 2))  # 1/8
        self.down4 = nn.Sequential(_conv_bn(c3, c4, 2), _Residual(c4, 2), _Residual(c4, 4))  # 1/16
        self.up3 = _conv_bn(c4 + c3, c3)
        self.up2 = _conv_bn(c3 + c2, c2)
        self.up1 = _conv_bn(c2 + c1, c1)
        self.up0 = _conv_bn(c1 + c0, c0)
        self.head = nn.Conv2d(c0, num_classes, 1)

    def forward(self, x):
        """x: float [B, 3, H, W], 값 범위 0~1."""
        x = (x - 0.5) / 0.25
        f0 = self.full(x)
        f1 = self.down1(f0)
        f2 = self.down2(f1)
        f3 = self.down3(f2)
        f4 = self.down4(f3)
        y = self.up3(torch.cat((_up_to(f4, f3), f3), 1))
        y = self.up2(torch.cat((_up_to(y, f2), f2), 1))
        y = self.up1(torch.cat((_up_to(y, f1), f1), 1))
        y = self.up0(torch.cat((_up_to(y, f0), f0), 1))
        return self.head(y)


def fuse_conv_bn(model):
    """추론 전용: Conv2d 바로 뒤의 BatchNorm2d를 합쳐 커널 수를 줄인다(결과는 같다)."""
    from torch.nn.utils.fusion import fuse_conv_bn_eval
    for module in model.modules():
        if isinstance(module, nn.Sequential):
            for i in range(len(module) - 1):
                if isinstance(module[i], nn.Conv2d) and isinstance(module[i + 1], nn.BatchNorm2d):
                    module[i] = fuse_conv_bn_eval(module[i], module[i + 1])
                    module[i + 1] = nn.Identity()
    return model


def build_model(arch):
    return SegNet(num_classes=int(arch.get("num_classes", NUM_CLASSES)),
                  widths=tuple(int(v) for v in arch.get("widths", (16, 32, 64, 96, 128))))


def pick_device():
    """CUDA를 실제로 쓸 수 있을 때만 "cuda"를 고른다. 아니면 "cpu"(느리지만 주행은 계속된다).

    - 순위 사이트는 제출할 때 채점 장치(자동(GPU 우선) / CPU / GPU(CUDA))를 고르고, 서버는
      ASSIGNMENT3_DEVICE를 설정한다(2026-12-11 확인, 값의 정확한 형식은 추론). CPU를 고르면 CPU를 쓴다.
    - torch.cuda.is_available()만 믿지 않는다. CUDA_VISIBLE_DEVICES가 빈 값이면 True인데도 장치 0이 없어
      첫 사용에서 죽었다(2026-12-11 로컬 확인). 드라이버나 GPU 세대가 빌드와 안 맞는 경우도 첫 커널에서야 드러난다.
    """
    requested = os.environ.get("ASSIGNMENT3_DEVICE", "").strip().lower()
    if requested == "cpu":
        return "cpu"
    try:
        if torch.cuda.is_available() and torch.cuda.device_count() > 0:
            torch.ones(1, device="cuda").add_(1).item()  # 커널 하나를 실제로 실행해 본다
            return "cuda"
    except Exception as error:
        print(f"segnet: CUDA unusable, using CPU ({error!r})", file=sys.stderr, flush=True)
    return "cpu"


class SegModel:
    """주행 중 추론용 래퍼. 첫 출력 전에 생성해 워밍업까지 끝낸다."""

    def __init__(self, weights_path, device="auto", half=True, warmup=20, fuse=True, cuda_graph=True, benchmark=True):
        if device == "auto":
            device = pick_device()
        self.device = torch.device(device)
        self._graph = None
        if self.device.type == "cuda":
            # 입력 크기가 고정이라 가장 빠른 커널을 한 번 고른다. 고른 커널이 프로세스마다 달라 결과가 조금씩 달라지므로
            # 평가 도구는 benchmark=False로 같은 입력에 같은 결과를 얻는다
            torch.backends.cudnn.benchmark = benchmark
            torch.backends.cudnn.deterministic = not benchmark
        checkpoint = torch.load(str(weights_path), map_location="cpu", weights_only=True)
        if tuple(checkpoint["classes"]) != CLASSES:
            raise ValueError("가중치의 클래스 순서가 코드와 다릅니다")
        net = build_model(checkpoint["arch"])
        net.load_state_dict(checkpoint["state_dict"])
        net.eval()
        if fuse:
            fuse_conv_bn(net)
        net.to(self.device)
        self.half = bool(half and self.device.type == "cuda")
        if self.half:
            net.half()
        self.net = net.to(memory_format=torch.channels_last)
        if cuda_graph and self.device.type == "cuda":
            try:
                self._setup_graph()
            except Exception as error:  # 그래프를 못 쓰는 환경이면 일반 경로로 돈다
                self._graph = None
                print(f"segnet: CUDA graph unavailable, eager mode ({error!r})", file=sys.stderr, flush=True)
        blank = np.zeros((IMAGE_HEIGHT, IMAGE_WIDTH, 3), np.uint8)
        for _ in range(max(0, int(warmup))):
            self.predict(blank)

    @torch.inference_mode()
    def _static_forward(self):
        x = self._static_in.permute(0, 3, 1, 2).contiguous(memory_format=torch.channels_last)
        x = x.half().div_(255.) if self.half else x.float().div_(255.)
        return self.net(x).argmax(1).to(torch.uint8)

    @torch.inference_mode()
    def _setup_graph(self):
        """한 장 입력의 전처리·신경망·argmax를 CUDA 그래프 하나로 묶는다.
        커널을 하나씩 실행하는 부담(특히 Windows)과 지연 흔들림이 줄어든다. 결과는 일반 경로와 같다."""
        self._static_in = torch.zeros((1, IMAGE_HEIGHT, IMAGE_WIDTH, 3), dtype=torch.uint8, device=self.device)
        self._host_in = torch.empty((IMAGE_HEIGHT, IMAGE_WIDTH, 3), dtype=torch.uint8).pin_memory()
        self._host_out = torch.empty((IMAGE_HEIGHT, IMAGE_WIDTH), dtype=torch.uint8).pin_memory()
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):  # cuDNN 커널 선택을 캡처 전에 끝낸다
                self._static_forward()
        torch.cuda.current_stream().wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            self._static_out = self._static_forward()
        self._graph = graph

    @torch.inference_mode()
    def _predict_graph(self, rgb):
        np.copyto(self._host_in.numpy(), rgb, casting="unsafe")
        self._static_in[0].copy_(self._host_in, non_blocking=True)
        self._graph.replay()
        self._host_out.copy_(self._static_out[0], non_blocking=True)
        torch.cuda.current_stream().synchronize()
        return self._host_out.numpy().copy()

    def _tensor(self, rgb):
        array = np.ascontiguousarray(rgb, dtype=np.uint8)
        if array.ndim == 3:
            array = array[None]
        x = torch.from_numpy(array).to(self.device, non_blocking=True)
        x = x.permute(0, 3, 1, 2).contiguous(memory_format=torch.channels_last)
        return x.half().div_(255.) if self.half else x.float().div_(255.)

    @torch.inference_mode()
    def logits(self, rgb):
        """rgb: (H, W, 3) 또는 (B, H, W, 3) uint8 → float32 logits (B, C, H, W) 텐서."""
        return self.net(self._tensor(rgb)).float()

    @torch.inference_mode()
    def predict(self, rgb, return_confidence=False):
        """rgb (H, W, 3) uint8 → 클래스 번호 (H, W) uint8. 배치 입력이면 (B, H, W)."""
        if self._graph is not None and not return_confidence and np.ndim(rgb) == 3:
            return self._predict_graph(rgb)
        scores = self.logits(rgb)
        if return_confidence:
            probability = scores.softmax(1)
            confidence, label = probability.max(1)
        else:
            label = scores.max(1).indices if scores.device.type == "cpu" else scores.argmax(1)
        label = label.to(torch.uint8).cpu().numpy()
        if np.ndim(rgb) == 3:
            label = label[0]
        if not return_confidence:
            return label
        confidence = confidence.cpu().numpy()
        return label, (confidence[0] if np.ndim(rgb) == 3 else confidence)
