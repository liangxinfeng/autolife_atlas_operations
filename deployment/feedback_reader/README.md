# 姿态、动作和抓取的只读位置服务

规划与姿态接管前会读取颈、腰腿、左右臂和左右夹爪六组实际位置，再同全身关节话题对齐。端点使用本机 ROS 域和机器人编号。反馈话题持续更新并不能证明这些主动刷新服务已经安装。

在抓取运行环境执行以下命令可验收完整链路。检测器仅订阅反馈并调用只读刷新服务。

```bash
python deployment/feedback_reader/check_pose_feedback.py --repeat 3
```

若缺少刷新服务，先核对 ROS 域、机器人编号和电机服务状态。对于使用 `autolife_robot_arm.process_worker.run_mod_motor_mp_control` 的兼容 SDK，使用运行原厂服务的 Python 解释器检查及安装适配器。已有接入的 367 可以直接运行检测器。

```bash
/home/ubuntu/autolife-v3/env/bin/python deployment/feedback_reader/install_feedback_reader.py
/home/ubuntu/autolife-v3/env/bin/python deployment/feedback_reader/install_feedback_reader.py --apply
```

安装器保留原工作进程入口的副本，默认仅检查；它不会重启服务。第一次接入后，在双臂已停放或支撑、夹爪无负载且遥操已结束时，由现场操作员重启对应机械臂服务并再次运行检测器。SDK 的工作进程入口或已有适配器内容不同，应先核对该版本。适配器复用原厂电机进程中的驱动与接收线程，沿用 367 的协议 2。
