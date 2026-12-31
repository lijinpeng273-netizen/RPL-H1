# H1 训练资产

本目录来自本地 `Forget-me-not-h1-main` 的 `assets/unitree_h1`，版本为
`b95fc6166997835062a103cdb9807cc2bd38f15f`。上游项目附带的许可证和
版权声明分别保存在 `LICENSE.FGN` 和 `NOTICE.FGN`。各模型文件及其引用的
21 个 STL 均原样复制。这里使用无灵巧手的 19 自由度型号。

| 文件 | H1 训练中的用途 |
| --- | --- |
| `mjcf/h1_training.xml` | 浮动基座、惯量、碰撞几何、力矩电机、IMU 与 D435 光学坐标系 |
| `meshes/*.STL` | 可选的可视网格 |
| `mjcf/h1.xml` | 读取 `home` 关键帧的初始基座高度和腿腰关节角 |
| `mjcf/h1_position.xml` | 按关节名读取位置环比例增益 |
| `urdf/h1.urdf` | 按关节名读取位置、速度和力矩边界 |

`rpl_training.h1.robot` 沿用 FGN 的 `config_values/loco/h1/robot.py`
中的速度反馈增益和行走动作缩放，在内存中构建训练场景。它设置 5 ms
物理步长，关闭机体内部的接触求解，在躯干的 D435 光学坐标系上加装
MuJoCo 相机。训练时可以关闭可视网格，保留全部碰撞几何。URDF 仅供
提取关节参数，其 ROS 包资源路径无需解析。

使用 `build_model()` 加载平地模型，再调用 `reset_home(model, data)`
初始化姿态。双臂使用[登阶样本的镜像中位姿态](../../../../docs/H1训练与迁移报告.md#双臂固定姿态)，实际控制时双腿和腰部接收 11 维策略动作。需要自定义地形时，可用 `model_xml()` 取得独立的 MJCF 树并
添加场景几何，再编译为 MuJoCo 模型。运行时无需访问上游仓库。
