# Trial-002 beta0早期对照

三组beta0为0、0.2、0.6；alpha固定0.4、buffer128、grad norm1、UTD4，其余使用002配置。基线复用第二轮001（beta0=.4），不加载旧模型，从头训练。

原002训练score在35M后起势，50M-55M均值约.8385，65M-75M约.90。故统一观察到75M；8192-agent布局下向上补足完整向量步。

重要：总训练调度预算仍为200,007,680步，新增fastdsac-stop-agent-steps=75000000只控制循环停止与末次保存/评估，保留原beta与各optimizer scheduler的进度。不是把beta退火压缩到75M。beta0=0也不是全程beta0；beta继续退火，截止时约为.375/.5/.75，基线相同步数约.625。

标准评估地图构造seed1，随机动作RNG42，reset0，沿用作者90步统计。最终评估仅辅助，首要比较达到并保持训练score .8/.9的步数与相同5M窗口的均值。不要将75M最终模型的评分直接和200M基线最终模型相比。

启动：激活venv和选定GPU后，bash scripts/fastdsac_trial002_beta_controls.sh。三组依次运行，各自独立进程，遇错即停止。无需编译C；仅给用户指令，不连接服务器。
