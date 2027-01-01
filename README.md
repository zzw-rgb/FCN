# FCN-ResNet50 语义分割学习代码

这个项目是一个偏学习用途的语义分割工程，核心模型是 **FCN + ResNet50**。它可以读取 VOC 格式数据集，完成训练、验证、单张图片预测，并把训练曲线和预测可视化结果保存到本地。

当前项目中 `train.py` 专门负责训练、验证和可选预测；`main.py` 专门负责测试单张图片，默认测试项目根目录下的 `test.jpg`。

> **使用前请先准备：** 仓库只放代码，不含数据集、测试图片和训练好的权重。
> 请按下面的“数据集格式”放入自己的数据；运行 `main.py` 时用 `--image` 指定图片，或在根目录放一张 `test.jpg`。
> `class_names.txt` 里的 `Dash` 是原来练习用的类别，换数据时请一起修改。

## 项目结构

```text
FCN/
|-- data/
|   `-- VOCdevkit/                 # LabelMe 转 VOC 的预处理脚本；VOC 数据集自备
|-- model/
|   `-- fcn.py                     # FCN-ResNet50 模型定义
|-- tools/
|   `-- check_dataset.py           # 检查数据集路径、图片和标签是否能正常读取
|-- utils/
|   |-- dataset.py                 # VOC 格式数据集读取和预处理
|   |-- metrics.py                 # Pixel Acc、Mean Pixel Acc、mIoU 等指标
|   `-- visualize.py               # mask 解码、预测样例保存
|-- weights/                       # 训练得到的模型权重
|-- img_out/                       # 训练曲线、预测 mask、叠加图
|-- config.py                      # 默认训练参数
|-- train.py                       # 训练、验证、预测的主逻辑
|-- main.py                        # 单张图片测试入口，默认预测 test.jpg
|-- test.jpg                       # 默认测试图片（自备）
|-- requirements.txt
`-- README.md
```

## 环境安装

```bash
pip install -r requirements.txt
```

如果你已经在 conda 环境中安装好了 PyTorch 和 torchvision，只需要补齐缺少的包即可：

```bash
pip install numpy Pillow matplotlib
```

## 数据集格式

训练代码默认读取 VOC 风格的数据集目录：

```text
VOC2012/
|-- JPEGImages/
|   |-- xxx.jpg
|   `-- yyy.jpg
|-- SegmentationClass/
|   |-- xxx.png
|   `-- yyy.png
|-- ImageSets/
|   `-- Segmentation/
|       |-- train.txt
|       `-- val.txt
|-- class_names.txt
`-- label_map.txt
```

关键要求：

- `JPEGImages/` 存放原始 RGB 图片。
- `SegmentationClass/` 存放单通道标签图，像素值就是类别 id。
- `train.txt` 和 `val.txt` 存放训练集、验证集样本名。
- 背景通常使用类别 id `0`。
- 目标类别从 `1` 开始编号。
- 忽略区域使用 `255`，训练损失会跳过这些像素。
- 如果存在 `class_names.txt`，代码会用它的行数作为类别数。

二分类时，`class_names.txt` 可以写成：

```text
_background_
Dash
```

## 模型介绍

本项目里的模型类名仍然叫 `FCN8s`，但内部已经改成了 **ResNet50 作为主干网络的 FCN**。保留 `FCN8s` 这个名字是为了不改动原来 `train.py` 和 `main.py` 的导入方式。

### FCN 是什么

FCN，全称 Fully Convolutional Network，是经典语义分割模型。它和普通图像分类网络的区别是：

- 分类网络输出一张图片的类别。
- 语义分割网络输出每个像素的类别。
- 所以模型最后输出的不是 `[B, num_classes]`，而是 `[B, num_classes, H, W]`。

其中：

- `B` 是 batch size。
- `num_classes` 是类别数。
- `H, W` 是输出 mask 的高和宽。

训练时，`CrossEntropyLoss` 会把每个像素都看成一个分类任务。预测时，对 `num_classes` 这个维度取 `argmax`，就能得到每个像素最终预测的类别 id。

### 为什么使用 ResNet50

原始 FCN 常用 VGG 作为主干网络，但 ResNet50 有残差结构，特征表达能力更强，也更常用于现代视觉任务。本项目使用 torchvision 的 `resnet50`，去掉原来的分类头，只保留卷积特征提取部分。

ResNet50 在本项目中的特征层含义如下：

```text
输入图片:        [B, 3, H, W]
stem + layer1:  [B, 256,  H/4,  W/4]
layer2:         [B, 512,  H/8,  W/8]    -> stage3 / feat3
layer3:         [B, 1024, H/16, W/16]   -> stage4 / feat4
layer4:         [B, 2048, H/32, W/32]   -> stage5 / feat5
```

这里选择 `layer2`、`layer3`、`layer4` 三个阶段，是因为它们分别对应 FCN-8s 中常见的 `1/8`、`1/16`、`1/32` 多尺度特征。

### 多尺度特征融合

深层特征语义强，但分辨率低；浅层特征分辨率高，但语义弱。FCN 的核心就是把它们融合起来：

```text
layer4 输出 1/32 特征
  -> 1x1/3x3 卷积得到粗分割 score
  -> 上采样到 1/16
  -> 加上 layer3 的类别分数图
  -> 上采样到 1/8
  -> 加上 layer2 的类别分数图
  -> 上采样回原图大小
  -> 输出 [B, num_classes, H, W]
```

这种方式让模型同时利用：

- `layer4` 的高级语义信息，用来判断“是什么”。
- `layer3` 的中层信息，用来补充结构。
- `layer2` 的较高分辨率信息，用来改善边界和位置。

## 训练

直接运行 `train.py` 默认就是训练：

```bash
python train.py
```

等价于：

```bash
python train.py --mode train
```

常用参数可以在 `config.py` 里改，也可以通过命令行覆盖：

```bash
python train.py --mode train --epochs 50 --batch-size 4 --image-size 256 256
```

如果想加载 torchvision 的 ResNet50 ImageNet 预训练参数：

```bash
python train.py --mode train --pretrained-backbone
```

训练完成后会保存：

```text
weights/best_fcn_resnet50.pth       # 验证集 mIoU 最好的权重
weights/last_fcn_resnet50.pth       # 最后一个 epoch 的权重
img_out/train_curves.png            # loss 和 mIoU 曲线
img_out/sample_0.png                # 验证集预测样例
```

## 继续训练

如果训练中断，可以用 `--resume` 从保存的 checkpoint 继续：

```bash
python train.py --mode train --resume weights/last_fcn_resnet50.pth
```

## 验证

在验证集上计算 loss、Pixel Acc、Mean Pixel Acc 和 mIoU：

```bash
python train.py --mode eval --checkpoint weights/best_fcn_resnet50.pth
```

如果不传 `--checkpoint`，默认会读取：

```text
weights/best_fcn_resnet50.pth
```

## 单张图片测试

`main.py` 是单张图片测试入口，默认读取项目根目录下的 `test.jpg`：

```bash
python main.py
```

输出会保存到：

```text
img_out/test_mask.png
img_out/test_overlay.png
```

如果要测试自己的图片：

```bash
python main.py --image path/to/image.jpg
```

如果要指定权重：

```bash
python main.py --checkpoint weights/best_fcn_resnet50.pth --image path/to/image.jpg
```

也可以直接使用 `train.py` 的 predict 模式：

```bash
python train.py --mode predict --checkpoint weights/best_fcn_resnet50.pth --image path/to/image.jpg
```

## 训练自己的数据集

把自己的数据整理成 VOC 格式后，指定 `--data-root`：

```bash
python train.py --mode train --data-root path/to/your/VOC2012
```

如果你使用 LabelMe 标注，可以用项目中的预处理脚本转换：

```bash
python data/VOCdevkit/preprocess_labelme_to_voc.py --voc-root data/VOCdevkit/VOC2012
```

注意事项：

- 标签图必须是类别 id 图，不是彩色可视化图。
- 图片和标签的文件名要能对应。
- `train.txt`、`val.txt` 中可以写样本 id，也可以写图片和 mask 路径。
- 如果类别数变化，建议同步更新 `class_names.txt` 或传入 `--num-classes`。

## 常用参数

| 参数 | 说明 | 默认值 |
| --- | --- | --- |
| `--mode` | 运行模式：`train`、`eval`、`predict` | `train` |
| `--data-root` | VOC 数据集根目录 | `data/VOCdevkit/VOC2012` |
| `--num-classes` | 类别数，不传则自动读取 `class_names.txt` 或使用配置 | `None` |
| `--image-size` | 训练和预测时 resize 后的尺寸 | `224 224` |
| `--batch-size` | 每次训练输入的图片数量 | `2` |
| `--epochs` | 训练轮数 | `30` |
| `--lr` | 学习率 | `1e-4` |
| `--checkpoint` | 验证或预测时加载的权重路径 | `None` |
| `--resume` | 从 checkpoint 继续训练 | `None` |
| `--pretrained-backbone` | 使用 ResNet50 ImageNet 预训练参数 | 默认关闭 |

## 输出结果怎么看

- `*_mask.png`：模型预测的彩色分割图。
- `*_overlay.png`：原图和预测 mask 的半透明叠加图。
- `sample_*.png`：训练结束后保存的验证集样例，通常包含原图、真实标签、预测结果。
- `train_curves.png`：训练 loss、验证 loss、训练 mIoU、验证 mIoU 曲线。

如果没有训练权重就运行 `main.py`，程序会提示：

```text
Warning: no trained checkpoint was found. Running predict with randomly initialized weights.
```

这表示代码流程是通的，但预测结果来自随机初始化模型，没有实际分割意义。先训练得到 `weights/best_fcn_resnet50.pth` 后，再运行 `main.py` 才能看到正常效果。

## 许可证

代码使用 [MIT 许可证](LICENSE)。
