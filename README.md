# 手写数字线性分类器 · 训练台

Flask + NumPy 实现的手写数字（10 类）softmax 线性分类器训练页面，支持
docker compose 一键启动，带批次级原子检查点、崩溃续训和权重下载。

## 功能

- 网页选择**带标签的像素 CSV**（首列为 0–9 标签，其余列为 0–255 像素），
  填写随机种子和训练轮数后启动训练。
- 每个 epoch 打乱样本顺序，使用**动量 SGD**（mini-batch）更新权重。
- 页面实时显示**已保存的批次数**、当前轮次、轮内批次、数据指纹等。
- 每个批次更新后做一次**原子检查点**（临时文件 + fsync + rename）。
  进程即使在写盘途中退出，重启后仍从上一个完整检查点继续。
- 续训需重新选择 CSV：内容哈希不一致时**拒绝续训并保留原进度**；
  种子或轮数变化同样拒绝。
- **确定性保证**：同一 CSV、种子、轮数下，续训与不中断训练得到的最终权重
  逐项一致（float64，字节级相同）。
- 训练结束后可从网页下载 `weights.npz`（含 `weights`、`bias`、`seed`、
  `epochs`、`csv_hash`）。

## 快速开始（Docker Compose）

```bash
docker compose up --build
# 浏览器打开 http://localhost:5000
```

检查点与上传文件保存在命名卷 `trainer_data`（容器内 `/data`）中，
容器重启后进度保留。停止并清空进度：

```bash
docker compose down            # 停止，保留数据卷
docker compose down -v         # 停止并删除数据卷（清空所有进度）
```

## 本地运行（无 Docker）

```bash
pip install -r requirements.txt
TRAINER_DATA_DIR=./data python3 app/web.py
# http://localhost:5000
```

生成一份可用于试验的合成 CSV：

```bash
python3 scripts/make_sample_csv.py samples/mnist_tiny.csv --n 200 --seed 1
```

## CSV 格式

- 纯数字、逗号分隔，无表头；每行一个样本。
- 第 1 列：整数标签，范围 0–9。
- 其余列：像素值，范围 0–255，所有行列数一致。
- 内部会将像素归一化到 `[0,1]`（除以 255）。

## 模型与训练

| 项目 | 取值 |
| --- | --- |
| 模型 | softmax 线性分类器（权重 + 偏置，偏置为增广矩阵最后一行） |
| 损失 | 平均 softmax 交叉熵 |
| 优化器 | 动量 SGD，`lr=0.1`，`momentum=0.9` |
| 批大小 | 32 |
| 精度 | 全程 float64 |
| 随机源 | 单个 `numpy.random.default_rng(seed)`（PCG64） |

权重初始化与每个 epoch 的 shuffle 都从同一个 RNG 流取数，因此整个训练
过程是 `(CSV, seed, epochs)` 的纯函数。

## 崩溃恢复与确定性是如何保证的

检查点 `checkpoint.npz` 在**每个批次**更新后原子写入，包含：

- 当前权重、动量缓冲；
- RNG bit-generator 的完整状态；
- **当前 epoch 的样本打乱顺序 `current_perm`**；
- 已完成 epoch 数、当前 epoch 已完成批次数、累计已保存批次数；
- CSV 内容指纹、种子、轮数、样本/特征维度、完成标志。

关键点：

1. **原子写**：先写同目录临时文件并 `fsync`，再 `os.replace` 原子改名并
   fsync 目录。写到一半进程死亡只会留下临时文件，上一个完整检查点不受影响。
2. **不重放、不多抽随机数**：epoch 内恢复时直接复用检查点里的
   `current_perm`，跳过已完成批次，不重新调用 `permutation`，因此 RNG 流
   与不中断运行完全对齐，后续所有 epoch 的 shuffle 也保持一致。
3. **epoch 边界**：完成一个 epoch 后先清空 `current_perm` 再落盘，恢复时
   才抽取下一个 epoch 的顺序。
4. **CSV 指纹**：对解析后的规范数组（标签 + 归一化像素）取 SHA-256，
   换行符差异不影响指纹，任何数值/样本/列变化都会改变指纹并拒绝续训。

测试通过子进程真实调用 `os._exit()` 模拟硬崩溃（含写盘途中崩溃），
比对续训与不中断两条路径的最终权重，断言 `ndarray` 逐项相等且字节相同。

## HTTP 接口

| 方法 | 路径 | 说明 |
| --- | --- | --- |
| GET | `/` | 训练页面 |
| GET | `/health` | 健康检查 |
| POST | `/api/train` | multipart 上传 `csv`、`seed`、`epochs`，启动或续训 |
| GET | `/api/status` | 查询状态（含 `total_batches_saved` 等） |
| POST | `/api/reset` | 清空检查点与进度 |
| GET | `/api/weights` | 训练完成后下载 `weights.npz`（未完成返回 409） |

## 测试

```bash
pip install -r requirements-dev.txt
python3 -m pytest tests/ -q
```

测试覆盖：

- 续训 vs 不中断权重逐项一致（含多次崩溃、写盘途中崩溃、epoch 边界）；
- CSV 内容/种子/轮数变化的拒绝与进度保留；
- CSV 校验、指纹稳定性；
- 完整 HTTP 生命周期、权重下载、错误处理。

## 目录结构

```
app/
  trainer.py            # 训练核心：数据加载、动量 SGD、原子检查点、恢复
  web.py                # Flask 路由
  templates/index.html  # 训练页面
scripts/make_sample_csv.py
tests/                  # pytest 测试 + 崩溃子进程 helper
Dockerfile
docker-compose.yml
requirements.txt
```
