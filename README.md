# Atlas 作业中枢

S3 双臂抓取、放置和多桌任务编排。在包根运行 `./start` 或使用桌面「Atlas 作业中枢」。只读检查使用 `./start --check`。ROS 入口是 `ros2 run autolife_atlas_operations atlas_operations`。正式启动统一由控制中心授权 grasp 资源。

| 目录 | 内容 |
|---|---|
| autolife_atlas_operations | 按既有职责划分的业务源码，窗口和视觉进程入口分别是 app.py、worker.py |
| assets | S3 模型、网格、识别和语音模型、默认配置 |
| data/machine | 本机驱动配置快照、夹爪标定、实测补偿和设置 |
| data/library | 姿态、动作、轨迹、纠偏参考、任务和播报音频 |
| data/runtime | 本版本的会话、持物记录、诊断和状态上报队列 |
| deployment | 启动环境、桌面模板、原厂适配和依赖说明 |
| test、docs | 离线测试、现场诊断和功能说明 |

## 迁移和使用

将整包放在同款 S3 的工作区 src 下。外部工作区可通过 ATLAS_WORKSPACE 指定。导航、原厂安装和本机配置分别可用 ATLAS_NAVIGATION_ROOT、ATLAS_FACTORY_ROOT、ATLAS_FACTORY_CONFIG 指定。校准和夹爪参数须匹配目标机器。更新软件前保留目标机的 data/machine 和 data/library。运行中的任务和上报队列仅用于原安装。新旧应用分别保存修改。

ROS、关节服务、原厂驱动、控制权和地图服务由目标机提供。地图、航点和链继续归导航模块管理。平台上报的配置与设备凭据由本机 ~/.config/autolife 管理。原厂扩展在 deployment 内保存，启动应用不会安装或重启驱动。

ROS 建议使用 colcon build --symlink-install --packages-select autolife_atlas_operations。桌面和 ROS 入口统一经过包内 start。

## 一键部署到同款 S3

将 343 的完整 Atlas 文件夹复制到同款、已配备原厂驱动、ROS Jazzy、工作区依赖、控制中心和导航的 S3 机器人。在新机器人上进入包目录，运行 `./deploy`。软件读取本机原厂 `robot.env` 的编号和通信域，按照本机原厂安装解析 SDK。343 的夹爪曲线、抓取补偿、动作、任务和纠偏参考直接复用。编号不同的机器使用独立的会话、持物和上报队列目录。

导航源码可以放在工作区的不同层级或使用不同文件夹名。Atlas 会按 ROS 包名选取本机正在使用的导航。完整模板的 `assets/runtime` 提供 Atlas 所用的离线依赖，复制时请保留此目录。

如果从公开分支全新检出，请从授权的完整模板补充 `assets/runtime` 或提供等价的工作区依赖。首次部署时可指定 343 模板资料的备份。该目录应包含 `machine/hardware.yaml` 和 `library/task_flows.json` 及它们引用的文件。

```bash
./deploy --data-from /备份/data
```

已有 Atlas 资料时直接执行 `./deploy`。脚本校验九个模型权重，按需恢复缺少的文件，再构建 ROS 包、通过桌面和 ROS 共用入口执行只读检查、安装桌面快捷方式。完整离线副本可以直接复用本地权重。在线恢复需要 curl 及 GitHub、Hugging Face 网络连接。

重复部署保留已有的 machine 和 library。部署会只读检查本机普通保持、带载保持、抓取交接服务、原厂状态，以及实时的 odom 到 base_link 坐标变换。已有能力直接复用。已验证的旧版驱动缺项时，自动备份并适配；只有需要重启时才在终端询问现场条件，重启后重新检查。非交互部署需要重启时会返回待处理状态，稍后在终端再次执行同一条命令即可。离线、无有效轮式里程计或未知驱动版本会报告具体原因。应用通过桌面图标按需启动。

## 恢复模型

五个识别与语音权重从原公开 Atlas 仓库的固定提交 `61c4969564ab183768a7e240dd651860e4252cec` 下载。`./deploy` 会逐个核对 `deployment/lfs-models.sha256`、复用本地文件并恢复缺项。四个 Qwen GGUF 由 `assets/models/qwen3-vl-4b/restore_weights.py` 从固定版本恢复。桌面清理使用 Qwen3-VL-4B，物体交互使用 Qwen3.5-4B。Qwen3.5 运行环境见 [运行器说明](assets/models/qwen3.5-4b/README.md)。离线环境可从已授权模板复制相同权重。

## 恢复机器人和现场资料

部署到已有 Atlas 安装的机器人时，保留该机的 `data/machine/` 和 `data/library/`。全新检出只提供这两个目录的占位文件。使用整套 343 模板备份恢复这两个目录，设置、任务模板、动作轨迹和视觉纠偏参考须保持原有相对路径。随后可用 `./start --check` 查看实际编号、通信域和 SDK 路径。

公开分支的两桌清理回归样例使用合成数据。终端凭据、现场动作库、相机实录和执行中的任务保存在对应机器上。
