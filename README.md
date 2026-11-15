RNN Visualization

Recurrent Neural Network · Unrolled Over Time

一个交互式循环神经网络（RNN）时间步展开与计算过程可视化项目。

本项目旨在通过动态交互、逐步计算和可视化图解，帮助学习者直观理解 RNN 的基本工作原理，包括输入向量、隐藏状态传递、权重矩阵计算以及输出分类过程。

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
* 示例参数采用 -5 到 5 范围内的随机整数。

3. 逐步计算过程

展示 RNN 单元内部的计算链路：

输入向量 → 状态传递 → 线性组合 → tanh 激活 → 输出

核心计算公式：

h(t) = tanh(Wxh · x(t) + Whh · h(t-1) + bh)

4. 交互式学习

* 下一步：手动推进一个时间步。
* 自动播放：自动展示 RNN 的计算过程。
* 重置：返回初始状态。
* 时间步进度：跟踪整个计算过程。

5. 输出结果展示

通过示例输入句子：

“I love you, China!”

观察模型在不同时间步中的状态变化，以及最终的积极或消极二分类演示结果。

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

1. 下载或克隆本项目：

git clone https://github.com/sjiayi093-debug/rnn-visualization.git

2. 进入项目目录：

cd rnn-visualization

3. 使用浏览器打开 index.html。

📁 项目结构

rnn-visualization/
│
├── index.html       # 网站首页
├── RNN.html         # RNN 可视化原始页面
├── 模型图解.md       # RNN 模型原理与计算说明
├── .gitignore       # Git 忽略配置
└── README.md        # 项目介绍文档

📌 项目说明

本项目主要用于学习和演示 RNN 的基本计算机制。

当前展示的是教学示例模型，使用随机示例参数帮助理解矩阵运算、隐藏状态传递和时间步展开，并不代表经过真实数据训练的情感分析模型。

刷新页面可能会重新生成示例参数，因此不同运行过程中的计算结果可能有所不同。

🎯 项目目标

通过可视化和交互式学习，将抽象的循环神经网络计算过程转化为直观、可操作、易于理解的学习体验。

⸻

Project: RNN Visualization
Repository: https://github.com/sjiayi093-debug/rnn-visualization
Live Demo: https://sjiayi093-debug.github.io/rnn-visualization/
