# Trial-002 PER alpha 对照

按用户批准只运行alpha=0、0.6、0.85三组，按该顺序串行，每个启动独立进程并从头训练。不加载002权重，也不运行Protein；alpha=0.4复用第二轮001作为参照。

固定：第一轮002的Actor/Critic学习率、各自结束学习率、初始log_std和weight decay；buffer=128、max_grad_norm=1、UTD=4、seed42、dense/default、PER长度32、beta0=0.4且继续按原方式退火至1。beta本身并非全程固定0.4。

训练请求预算每组2亿步，8192-agent布局下实际200,007,680步；标准评估地图构造seed1、动作采样seed42、reset seed0；保留作者90步统计口径。本次不修改训练器、评估器或SPS设置。

alpha=0仍使用同一PER片段接口，但均匀抽样；IS权重为1，因此beta在此组不影响损失加权。不同alpha可能改变抽样随机数消耗，seed42不保证各组逐位相同的轨迹。

在服务器tmux中激活venv、指定空闲GPU和现有网络环境后：

```bash
bash scripts/fastdsac_trial002_alpha_controls.sh
```

run名称：FastDSAC-trial002-alpha0-beta0.4-seed42、FastDSAC-trial002-alpha0.6-beta0.4-seed42、FastDSAC-trial002-alpha0.85-beta0.4-seed42。

优先比较相同步数训练score与起势位置，再检查最终SP/HR/碰撞；不因单个最终SP最高就判断整体最优。脚本遇到失败会退出，避免跳过某组后误认为三组已完成。无需编译C；本地只验证配置，不访问服务器或代为启动训练。
