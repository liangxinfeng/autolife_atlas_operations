# 抓取与任务流程

现场从桌面「抓取与任务流程」或工作区的 `bin/grasp` 启动。在已安装的 ROS 工作区内也可运行包根目录的 `./start`，它调用同一入口。

## 去哪里改

源码在 `autolife_shelf_grasp_306/`。窗口入口是 `app.py`，相机、识别和规划工作进程入口是 `worker.py`。

| 目录 | 职责及常用入口 |
| --- | --- |
| `workflow/` | 任务步骤、顺序、缺失目标策略、暂停恢复、播报。由 `task_flow_ui.py` 调用 `task_runtime.py`。 |
| `cleanup/` | 垃圾类别录入、桌面候选和跳过规则，从 `table_cleanup.py` 开始。 |
| `perception/` | 相机、识别分割、深度、目标几何和跨帧匹配。 |
| `grasp/` | 左右手选择、原地可达性、预抓与抓取规划、夹爪及补偿。 |
| `placement/` | 持物记录、放置请求、支撑面、下降松爪和退出路径。 |
| `navigation/` | 航点、停靠链、底盘调整和导航交接。 |
| `motion/` | 执行器、控制权、反馈、准备和复位。 |
| `poses/` | 姿态与动作页面、固定动作运行、镜像和关节输出。 |
| `teaching/` | 示教录制、编辑、轨迹回放和遥操接口。 |
| `visual_actions/` | 物体参照、动作纠偏与视觉参考图。 |
| `platform_support/` | 运行配置、标定、资源查找与机器人接口。 |

这些目录是同一个 Python 包的源码搜索目录，保留原有模块名。例如，文件 `workflow/task_runtime.py` 仍通过 `autolife_shelf_grasp_306.task_runtime` 导入。ROS、子进程和外部调用方沿用同一个模块身份。

## 配置、数据与测试

- `config/`、`models/`、`urdf/` 分别保存配置、模型和机械结构资源。
- `data/fixed_actions/` 保存动作、轨迹和视觉参考，`data/task_flows.json` 保存任务。每次运行的实录在 `data/sessions/`。
- `test/` 中的回归用例按相同业务领域归类。`test/probes/` 是现场诊断工具，`test/replay/` 是回放工具，`test/smoke/` 是启动或界面检查。现场工具与离线用例分开运行。
- `docs/guides/` 是专题说明，`docs/history/` 保存历史发布记录，`deployment/`、`integration/` 保存部署和厂商集成资料。

[现场功能说明](README_ZH.md) · [任务编排说明](docs/guides/WORKFLOWS_ZH.txt) · [项目维护约定](AGENTS.md)
