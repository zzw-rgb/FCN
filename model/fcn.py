from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models


def _resnet50(pretrained: bool):
    """创建 ResNet50 主干网络。

    这里单独封装一层，是为了同时兼容新版和旧版 torchvision：
    - 新版 torchvision 推荐使用 weights=...
    - 旧版 torchvision 使用 pretrained=True/False
    """
    try:
        # torchvision 0.13+ 使用 weights 参数管理预训练权重。
        # pretrained=True 时会尝试下载或读取本地缓存的 ImageNet 预训练权重。
        weights = models.ResNet50_Weights.DEFAULT if pretrained else None
        return models.resnet50(weights=weights)
    except AttributeError:
        # 老版本 torchvision 没有 ResNet50_Weights，只支持 pretrained 参数。
        return models.resnet50(pretrained=pretrained)


class FCN8s(nn.Module):
    """以 ResNet50 为主干网络的 FCN 分割模型。

    这个类名仍然保留为 FCN8s，是为了不改动 train.py/main.py 中已有的导入方式。
    结构思想仍然是 FCN-8s 风格：
    1. 用 ResNet50 提取 1/8、1/16、1/32 三个尺度的特征；
    2. 每个尺度用 1x1 卷积映射成 num_classes 个类别分数图；
    3. 从最深层 1/32 特征开始逐级上采样，并和浅层特征相加融合；
    4. 最后上采样回输入图片大小，输出每个像素属于各类别的 logits。
    """

    def __init__(
        self,
        num_classes: int,
        pretrained_backbone: bool = False,
        classifier_channels: int = 512,
    ):
        super().__init__()

        # ResNet50 原本是分类网络，最后有 avgpool 和 fc 分类层。
        # 做语义分割时，我们不需要全局池化和全连接分类头，只保留前面的卷积特征提取部分。
        #
        # ResNet50 的卷积部分可以拆成：
        # stem:   conv1 + bn1 + relu + maxpool，输出尺寸约为输入的 1/4
        # layer1: 输出尺寸仍为 1/4，通道数 256
        # layer2: 输出尺寸为 1/8， 通道数 512
        # layer3: 输出尺寸为 1/16，通道数 1024
        # layer4: 输出尺寸为 1/32，通道数 2048
        #
        # FCN-8s 的核心是从 1/32 融合到 1/16，再融合到 1/8，
        # 所以下面会保存 layer2/layer3/layer4 三个阶段的输出。
        backbone = _resnet50(pretrained_backbone)
        self.stem = nn.Sequential(
            backbone.conv1,
            backbone.bn1,
            backbone.relu,
            backbone.maxpool,
        )
        self.layer1 = backbone.layer1
        self.stage3 = backbone.layer2  # output stride 8,  channels 512
        self.stage4 = backbone.layer3  # output stride 16, channels 1024
        self.stage5 = backbone.layer4  # output stride 32, channels 2048

        # score_stage3/4/5 是 FCN 的“分割头”。
        # 它们的作用是把不同通道数的 ResNet 特征图，统一映射成 num_classes 通道的类别分数图。
        #
        # 举例：num_classes=2 时，输出通道就是 2。
        # 对于每个像素位置，通道 0 表示背景分数，通道 1 表示目标分数。
        # 预测时取分数最大的通道作为该像素类别。
        self.score_stage3 = nn.Conv2d(512, num_classes, kernel_size=1)
        self.score_stage4 = nn.Conv2d(1024, num_classes, kernel_size=1)
        self.score_stage5 = nn.Sequential(
            # 最深层 layer4 有 2048 个通道，语义信息最丰富。
            # 这里先用 3x3 卷积把通道压到 classifier_channels，降低计算量。
            nn.Conv2d(2048, classifier_channels, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Dropout2d(0.1),
            # 继续用 1x1 卷积做通道混合，不改变空间尺寸。
            nn.Conv2d(classifier_channels, classifier_channels, kernel_size=1),
            nn.ReLU(inplace=True),
            nn.Dropout2d(0.1),
            # 最后一层输出 num_classes 个通道，作为 1/32 尺度的粗分割结果。
            nn.Conv2d(classifier_channels, num_classes, kernel_size=1),
        )

        self._init_score_layers()

    def _init_score_layers(self):
        """初始化新增的分割头卷积层。

        ResNet50 主干可以加载 ImageNet 预训练参数，但 score_stage3/4/5
        是我们自己新加的语义分割分类头，没有预训练参数，所以需要初始化。
        """
        for module in [self.score_stage3, self.score_stage4, *self.score_stage5]:
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(module.weight, mode="fan_out", nonlinearity="relu")
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def forward(self, x: torch.Tensor):
        """前向传播。

        输入:
            x: [B, 3, H, W]，B 是 batch size，H/W 是输入图片高宽。

        输出:
            score: [B, num_classes, H, W]，每个像素位置都有 num_classes 个类别分数。
            训练时 CrossEntropyLoss 会直接使用这个 logits；预测时取 argmax 得到类别 id。
        """
        input_size = x.shape[-2:]

        # 1. 提取 ResNet50 多尺度特征。
        # feat3 对应 1/8 尺度，细节更多；
        # feat4 对应 1/16 尺度，语义更强；
        # feat5 对应 1/32 尺度，语义最强但空间分辨率最低。
        x = self.stem(x)           # [B, 64,   H/4,  W/4]
        x = self.layer1(x)         # [B, 256,  H/4,  W/4]
        feat3 = self.stage3(x)     # [B, 512,  H/8,  W/8]
        feat4 = self.stage4(feat3)  # [B, 1024, H/16, W/16]
        feat5 = self.stage5(feat4)  # [B, 2048, H/32, W/32]

        # 2. 先在最深层 1/32 特征上得到粗分割结果。
        # 此时 score 的空间尺寸很小，但每个位置包含较强的全局语义。
        score = self.score_stage5(feat5)

        # 3. 上采样到 1/16，并与 layer3 的分类分数相加。
        # 这种“深层语义 + 浅层定位”的融合方式，是 FCN-8s 的关键。
        # align_corners=False 是 PyTorch 中语义分割上采样的常用设置，
        # 能避免不同输入尺寸下出现过强的角点对齐依赖。
        score = F.interpolate(score, size=feat4.shape[-2:], mode="bilinear", align_corners=False)
        score = score + self.score_stage4(feat4)

        # 4. 再上采样到 1/8，并与 layer2 的分类分数相加，让边界定位更细。
        score = F.interpolate(score, size=feat3.shape[-2:], mode="bilinear", align_corners=False)
        score = score + self.score_stage3(feat3)

        # 5. 最后上采样回原图大小，保证输出 mask 和输入图片尺寸一致。
        score = F.interpolate(score, size=input_size, mode="bilinear", align_corners=False)
        return score


def test_model(
    num_classes: int = 2,
    image_size: tuple[int, int] = (224, 224),
    pretrained_backbone: bool = False,
    device: str | torch.device | None = None,
):
    """快速检查模型是否能正常前向传播。

    这个函数不会训练模型，只是随机生成一张假图片，确认：
    1. 模型可以成功创建；
    2. 前向传播没有维度错误；
    3. 输出尺寸仍然是 [B, num_classes, H, W]。
    """
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    model = FCN8s(num_classes=num_classes, pretrained_backbone=pretrained_backbone).to(device)
    model.eval()

    x = torch.randn(1, 3, image_size[0], image_size[1], device=device)
    with torch.no_grad():
        y = model(x)

    print("FCN-ResNet50 model test")
    print(f"device: {device}")
    print(f"input shape:  {tuple(x.shape)}")
    print(f"output shape: {tuple(y.shape)}")
    print(f"num classes:  {num_classes}")
    return y.shape


if __name__ == "__main__":
    test_model()
