**中文** | [English](README.en.md)

RNN Visualization

Recurrent Neural Network · Unrolled Over Time

一个交互式循环神经网络（RNN）时间步展开与计算过程可视化项目。

本项目旨在通过动态交互、逐步计算和可视化图解，帮助学习者直观理解 RNN 的基本工作原理，包括输入向量、隐藏状态传递、权重矩阵计算以及输出分类过程。

**这个项目对 AI 产品经理证明什么：**

- **技术理解**：能讲清 RNN 的输入、隐藏状态、权重矩阵、训练数据与评估口径，方便与算法侧沟通。
- **验收与质量**：建立了 64 项 Chrome 端到端检查、Python/JS 分词对照测试，并用不参与调参的固定测试集报告结果。
- **用户验证闭环**：5 位用户 v1→v2 复测，把「看不懂公式」的反馈落到 P0 改版，再复测验证改进。

## 项目速览（STAR）

| | |
| --- | --- |
| **情境 S** | 初学者只看到一行 RNN 公式，很难和“输入句子到分类结果”对应起来。 |
| **任务 T** | 让没有算法背景的人看懂每一步怎么算，并能手算核对。我负责产品定义、验收标准和取舍。 |
| **行动 A** | 保持 3 维；离线训练真实参数；加符号说明和逐步传递说明；按两批试用反馈改版。 |
| **结果 R** | 第一批 5 人独立完成从 60% 升到 100%；测试集准确率 84.21%；第二批理解自评均分 3.2，已折叠参数表，尚未复测。 |

## 用户和痛点

**给谁：** 刚学 RNN 的 AI 产品经理、学生和非算法岗同学。

**痛点：** 课本只给一行公式 `h_t = tanh(Wxh·x_t + Whh·h_{t-1} + bh)`，很难和“输入句子 → 隐藏状态 → 积极/消极”对应起来。目标是“看懂”，不是刷最高准确率。

## 设计取舍

| 取舍 | 选了什么 | 为什么 | 代价 |
| --- | --- | --- | --- |
| 隐藏状态维度 | 保持 3 维 | 3×3 矩阵能摊开讲、能手算 | 容量小 |
| token 上限 | 20 提到 60 | 中文句子普遍较长 | 长句仍会截断 |
| 参数来源 | 随机数改为离线训练 | 随机参数让分类结果没有意义 | 只能训练很小的模型 |
| 权重精度 | 保留 2 位小数后重新测试 | 页面显示的数必须就是计算用的数 | 准确率 84.64% 降到 84.21% |

![RNN 时间步展开可视化](assets/preview.png)

🌐 在线体验

Live Demo：

https://sjiayi093-debug.github.io/rnn-visualization/

无需安装任何软件，打开浏览器即可体验。

✨ 核心功能

1. RNN 时间步展开可视化

* 展示 RNN 从初始状态到最终状态的完整时间序列。
* 直观观察每个时间步的输入和隐藏状态。
* 展示隐藏状态在不同时间步之间的传递过程。

2. 模型参数展示

* 词向量维度：3
* 隐藏状态维度：3
* 展示输入权重矩阵 Wxh。
* 展示循环权重矩阵 Whh。
* 展示偏置向量 bh。
* 参数来自公开中英文情感数据集（SST-2 + ChnSentiCorp）的离线训练，已四舍五入到 2 位小数并保存在 model.json；刷新页面不会改变参数。
* 展示当前输入句子的词向量；词表外的 token 会标注「未登录词,使用 <UNK> 向量」。

3. 逐步计算过程

展示 RNN 单元内部的计算链路：

输入向量 → 状态传递 → 线性组合 → tanh 激活 → 输出

核心计算公式：

h(t) = tanh(Wxh · x(t) + Whh · h(t-1) + bh)

4. 交互式学习

* 下一步：手动推进一个时间步。
* 自动播放：自动展示 RNN 的计算过程。
* 重置：返回初始状态（不改变参数）。
* 时间步进度：跟踪整个计算过程。
* 快捷键：→ 下一步、空格 自动播放 / 暂停、R 重置。
* 支持任意输入（中文按单字、英文单词、数字串、标点、emoji 各自成 token），最多 60 个 token。
* 「先认符号」：用大白话解释 x_t、h_{t-1}、Wxh、Whh、bh、h_t、score。
* 隐藏状态传递说明：每一步动态解释 h_prev → Whh → v → +u+bh → z → tanh → h_t。

5. 输出结果展示

默认输入句子是 “I love you, China!”，也可以输入任意中英文、数字、标点或 emoji；确认后整个时间步展开图会按输入的 token 重新生成（最多 60 个 token）。

观察模型在不同时间步中的状态变化，以及最终的积极或消极二分类结果。当前模型为 3 维 RNN，在测试集上准确率 84.21%（2,544 / 3,021；多数类基线 53.8%）。

🧠 RNN 工作原理

循环神经网络（Recurrent Neural Network，RNN）是一种用于处理序列数据的神经网络。

与普通前馈神经网络不同，RNN 会将前一个时间步的隐藏状态传递给当前时间步，使网络能够保留之前的信息。

其核心思想是：

* 接收当前时间步的输入。
* 结合前一个时间步的隐藏状态。
* 通过权重矩阵进行线性计算。
* 使用 tanh 激活函数更新隐藏状态。
* 将新的隐藏状态传递给下一个时间步。

🛠️ 技术实现

* HTML：网页结构。
* CSS：页面布局与视觉设计。
* JavaScript：交互逻辑和计算过程。
* Vue：交互页面构建。
* LaTeX：数学公式展示。
* Mermaid：网络结构与流程图展示。

🚀 如何使用

在线使用

直接访问：

https://sjiayi093-debug.github.io/rnn-visualization/

本地运行

页面通过 fetch 读取同目录的 model.json，所以不能直接双击 index.html（file:// 下 fetch 会被浏览器拦截）。请启动一个本地静态服务：

1. 下载或克隆本项目：

git clone https://github.com/sjiayi093-debug/rnn-visualization.git

2. 进入项目目录并启动静态服务器：

cd rnn-visualization
python3 -m http.server 8765

3. 浏览器访问 http://127.0.0.1:8765/index.html

如果 model.json 读取失败，页面会显示「模型加载失败」提示与重试按钮，不会白屏。

📁 项目结构

rnn-visualization/
│
├── index.html                         # 网站首页
├── RNN.html                           # RNN 可视化页面（与 index.html 保持完全一致）
├── model.json                         # 训练后的权重、词表与评估指标（页面加载时读取）
├── 模型图解.md                         # RNN 模型原理与计算说明
├── assets/preview.png                 # README 预览截图
├── interview/                         # 项目案例与用户验证材料（案例、测试、迭代）
├── .gitignore
├── README.md
└── train/                             # 离线训练与验证脚本（不进入网页）
    ├── tokenizer.py                   # 与网页 JS 相同规则的 Python 分词实现
    ├── tokenize_parity.py / tokenize_parity.mjs  # Python / JS 分词逐 token 对照测试
    ├── download_data.py               # 下载 SST-2 / ChnSentiCorp / weibo_senti_100k 的公开 parquet
    ├── data.py                        # 划分 train/val/test、建词表、编码
    ├── train.py                       # NumPy 手写 3 维 RNN（BPTT + Adam + 早停 + dropout + label smoothing）
    ├── export_model.py                # 四舍五入、重新评估测试集、导出 model.json
    ├── e2e_test.mjs                   # 真实 Chrome 端到端测试
    └── training_report.json           # 本次训练/测试/样例预测的完整记录

📌 模型与训练说明

当前页面使用一个小型 3 维 RNN 情感分类模型，结构与页面公式严格一致：

h(t) = tanh(Wxh · x(t) + Whh · h(t-1) + bh),  h0 = [0,0,0]
score = h0 + h1 + h2,  score ≥ 0 → 积极，否则 → 消极

* 训练数据：SST-2（英文）+ ChnSentiCorp（中文）公开情感数据集，混合训练。
  额外尝试过补充中文 weibo_senti_100k（清洗后约 11.7 万条）以及平衡词表；验证集没有提升，最终模型未并入 weibo。
* 划分：训练集 75,128 / 验证集 2,072 / 测试集 3,021 条（测试集全程不参与训练与调参）。
  注：SST-2 官方 test 标签未公开（全部为 -1），所以英文测试集是从 SST-2 官方 train 中
  用固定随机种子分层留出的 1,821 条；中文测试集为 ChnSentiCorp 官方 test 的 1,200 条。
* 词表：训练集最高频的 5,000 个 token + <UNK>；网页遇到词表外 token 使用 <UNK> 向量并标注。
* 词向量 3 维、隐藏状态 3 维；Wxh 3×3、Whh 3×3、bh 3 维，共 15,024 个可训练参数。
* 训练：NumPy 手写 BPTT，Adam，梯度裁剪 1.0，按验证集准确率早停，多个随机种子（41–45）选验证集最优；
  最终配置使用 embedding dropout 0.1 + label smoothing 0.05。
* 测试集准确率（用四舍五入到 2 位小数的权重评估）：**84.21%**（2,544 / 3,021），上一版为 82.72%；
  多数类基线 53.8%。分语言：英文 86.93%，中文 80.08%。
* 网页输入最多 60 个 token（超出截断并提示），与训练/评估时的输入长度一致（上一版为 20）。

本轮调参（验证集最佳）：20 token 基线 78.76% → 60 token 78.96% → 60 token + dropout 0.1 79.68% →
60 token + dropout 0.1 + label smoothing 0.05 **80.65%**（最终，测试集 84.21%）。
补充 weibo_senti_100k 的几组对照验证集反而更低（约 77.8%–78.7%），因此没有并入最终模型。

模型很小，对反讽、否定、长句等情况可能出错。完整指标、种子与 8 句样例预测见 train/training_report.json
（8 句样例本次全部与人工判断一致）。

📈 重新训练 / 更新 model.json

在项目根目录执行：

    python3 train/download_data.py
    python3 train/data.py --vocab-size 5000 --vocab-mode raw --exclude-weibo
    python3 train/train.py --vocab-size 5000 --data-tag noweibo --seeds 41 42 43 44 45 --epochs 40 --lr 0.005 --dropout 0.1 --label-smoothing 0.05 --tag final --export

说明：

* 依赖 Python 3（numpy、pandas、pyarrow、requests、regex）。
* train.py 训练结束后会把验证集最优的权重四舍五入到 2 位小数、用四舍五入后的权重重新在测试集评估，并覆盖仓库根目录的 model.json；同时更新 train/training_report.json。
* 只想从已保存的最好参数重新导出：python3 train/export_model.py --tag final
* 验证分词一致性（Python 与网页 JS 必须逐 token 相同）：python3 train/tokenize_parity.py --all
* 真实 Chrome 端到端测试（需在 chrome://inspect/#remote-debugging 开启远程调试）：node train/e2e_test.mjs

🚀 线上部署

1. 把改动提交并推送到 main 分支：git add . && git commit -m "训练 RNN 情感模型并接入 model.json" && git push origin main
2. GitHub Pages 从 main 分支根目录 / 部署（本仓库已是该配置），推送后等待 Pages 构建完成。
3. 打开 https://sjiayi093-debug.github.io/rnn-visualization/ 验证；一次硬刷新（Cmd+Shift+R）以避开旧缓存。
4. 页面必须通过 HTTP(S) 访问（本地用 python3 -m http.server 8765）；直接 file:// 打开时 fetch 读不到 model.json，页面会给出加载失败提示。

🎯 项目目标

通过可视化和交互式学习，将抽象的循环神经网络计算过程转化为直观、可操作、易于理解的学习体验。

## 结果：真人试用

2026-12-18，5 人，改版前后同一批人各测一轮。手工记录，未做前后测和盲测，不能当统计结论。

| 指标 | 改版前 | 改版后 |
| --- | --- | --- |
| 独立完成任务 | 60% | 100% |
| 能解释某一步的 h | 40% | 80% |
| 能说清隐藏状态怎么传递 | 60% | 100% |
| 理解自评（满分 5） | 3.6 | 4.6 |

> “能清楚看到上一时刻隐藏状态如何参与当前计算，整个过程更透明。”（U03）

> “终于理解为什么需要上一步的隐藏状态……但让我完全独立解释数学计算还是有一点困难。”（U04）

### 第二批：另外 5 人（不限于学过机器学习的人）

5 位真实用户：常网购的学生、做饭的上班族、不熟数码产品的人、做运营的人、懂设计和技术的人。测的是折叠参数表之前的版本，改后尚未复测。

| 项目 | 结果 |
| --- | --- |
| 换句子跑完 | 自己完成 3 人，提示后 2 人 |
| 解释第 3 步的 h | 能 1 人，部分能 3 人，不能 1 人 |
| 说清 h 怎么传 | 能 2 人，模糊 3 人 |
| 理解自评（满分 5） | 平均 3.2 |
| 推荐（0–10） | 平均 7.4 |

这批比上一批低很多，说明对没有基础的人仍然偏难。最卡的是矩阵和公式一次出现太多；最有用的是逐步播放和“为什么还要上一步的 h”。

**据此改了：** 参数表和逐项矩阵计算默认折叠，先看当前这一步。

## 失败案例

1. **第一版看得热闹、没看懂。** 独立完成只有 60%，没到事先定的门槛；卡在公式字母和“为什么要用上一步的 h”。加了“先认符号”和逐步传递说明后复测达标。
2. **20 个 token 上限砍掉大量中文内容。** 提到 60 后仍有约一半以上的中文评论样本被截断，只算缓解。
3. **加数据没有变好。** 补充约 11.7 万条微博数据后验证集反而没有超过原方案，最终没有并入。

## 我做了什么，AI 做了什么

- **我：** 产品定义、验收标准和关键取舍。例如坚持保留 3 维以便手算，要求测试集不参与调参。
- **AI 编程代理：** 辅助写代码和跑实验。

**精简版 PRD 与思考笔记：** [interview/01-项目案例.md](interview/01-项目案例.md)

📚 项目案例与用户验证

一页纸项目案例、用户测试结果、**5 位用户 v1→v2 复测**与原始数据见
[interview/README.md](interview/README.md) 与 [interview/用户测试结果.md](interview/用户测试结果.md)。
（5 人小样本、非随机、未做前后测，不能当作统计结论。）
