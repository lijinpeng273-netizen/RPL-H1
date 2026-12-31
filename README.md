# H1 单前相机地形行走训练

本仓库基于 RPL，使用 MuJoCo 和 PyTorch 训练 Unitree H1。保留 19 轴物理模型，策略只控制双腿 10 轴和腰部偏航 1 轴。双臂使用从 H1 登阶数据提取的固定姿态，训练和评估均无需动作文件。

在装有 Conda 的服务器上，从仓库根目录运行 `bash install_h1.sh` 安装并验证 H1 训练环境。详见[服务器安装和训练命令](docs/H1训练与迁移报告.md#服务器操作)。

1. 分别训练踏石、楼梯、坡道三个 PPO 教师。教师可以读取局部地形高度图。
2. 使用相同教师训练两个 FGN 学生，选择纯蒸馏或模仿预热后逐渐加入 PPO。两个学生都只使用前置深度相机，折返时保留记忆。

训练入口默认使用 H1。历史 19 维动作模型与当前 11 维策略不兼容，需要重新训练教师和学生。物理仿真、深度射线和奖励计算在 CPU 上完成，神经网络可以使用 GPU。

- [固定姿态、训练流程和验证记录](docs/H1训练与迁移报告.md)
- [36 项奖励函数及权重](docs/H1奖励函数对照.md)
- [H1 模型资产来源](rpl_training/data/robots/h1/README.md)

## 原始研究

**[CoRL 2026] RPL: Learning Robust Humanoid Perceptive Locomotion on Challenging Terrains**

<p align="center">
  Yuanhang Zhang, Younggyo Seo, Juyue Chen, Yifu Yuan, Koushil Sreenath,
  Pieter Abbeel<sup>†</sup>, Carmelo Sferrazza<sup>†</sup>, Karen Liu<sup>†</sup>, Rocky Duan<sup>†</sup>, Guanya Shi<sup>†</sup>
</p>

<p align="center">
  <strong>
    <a href="https://rpl-humanoid.github.io/">Project Website</a> |
    <a href="https://arxiv.org/abs/2602.03002">Paper</a> |
    <a href="https://youtu.be/HLWY-KYt4gk">Video</a>
  </strong>
</p>
