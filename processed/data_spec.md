# T3 主实验数据规范 v3

版本候选：`fe_t3_v3_20261209`。状态：**COLLECTION_ACCEPTED / RAW_PUBLISHED / PROCESSED_RELEASED（T3 R2）**（2026-12-13）。T3 8704格原始版本为 `S1/raw_data/t3_fe_v3_8704_20261213/`（manifest `7527683f…ef57f`）；统一 processed v3 已发布到 `Multi-Scale-PI-HGNN/processed/T1,T2,T3`，T3 采用 R2 开发划分（train 4655 / val 1177 / benchmark 1004 / confirmation 1192 / blocked 676）。本轮只做数据；未训练、未评分。

## 0.1 2026-12-13 原始版本发布状态（历史；processed 随后发布）

- 原始入口：`S1/raw_data/t3_fe_v3_8704_20261213/cells_8704.jsonl`；8,704 格，68 设计×128 荷载配置。
- 角色：train 3,696；val 840/1,056/240；benchmark 504/440/60；confirmation 672/440/80；blocked 676。
- 来源：old3072=3,072（引用 `../three_topology_fe_v2_9216`，不复制）；pilot24=24；segment1_v2=12；bulk_5596=5,596。
- 状态：raw **READY_FOR_RESEARCH_HANDOFF**；stats **not_fitted**；normalization **not_applied**；processed **NOT_READY**；training **not_run**。
- 发布报告：`S1/docs/research_reset_20261209/raw_publication_20261213/`。

### 2026-12-13 研究侧读取复核

输入补充包 `t3_fe_v3_8704_20261213_inputs_r1` 绑定128个荷载向量、冻结角色和批采坐标说明，manifest SHA256 `97d1cb0f4d73384d39d8767ee39ca634de15d5b001135155db6953f9e6c82781`。bulk 的 case_name 为运行别名，工况定位以 cell_id、field_id、field_index 和分片内 field_ids 为准。

原始发布的4格抽查统计仅表示选定的数值检查。旧脚本为检查NPZ成员形状与类型物化了覆盖全部8704格的响应数组，涉及confirmation和blocked，未发现训练、评分或模型选择使用。本次独立审阅仅解析NPY头及ID元数据。174组原始分片同时含train与封存样本，预处理需物理分离后再拟合训练统计。

## 0.2 2026-12-13 processed v3 R2 发布（当前）

- 发布目录：`Multi-Scale-PI-HGNN/processed/T1`、`T2`、`T3`；根 `dataset_manifest.json` 与外部 `processed_receipt.json`。
- 数据源：T3 主包 `raw_data/t3_fe_v3_8704_20261213`（manifest `7527683f…ef57f`）+ 输入补充 `t3_fe_v3_8704_20261213_inputs_r1`（manifest `97d1cb0f…2781`）；T1/T2 来自 `raw_data/three_topology_fe_v2_9216`（manifest `0612fa18…`）。
- T3 实验角色（R2，基线比较分母 **6836** = train 4655 + val 1177 + benchmark 1004）：
  - train 4655；val-design 475；val-load 637；val-joint 65；
  - benchmark-design 504；benchmark-load 440；benchmark-joint 60；
  - confirmation-design 672；confirmation-load 440；confirmation-joint 80；
  - blocked 676；全量 **8704**。
  - 原始角色 `raw_role` 与实验角色 `experiment_role` 分列保留；confirmation 1192 与 blocked 676 的身份/集合不变。
- T1/T2 各 768 格（16/4/4 设计、20/6/6 荷载组，确定性冻结）：train 320；val_design 80、val_load 96、val_joint 24；test_design 80、test_load 96、test_joint 24；blocked 48。T1+T2=1536，占全量活动集 **15.0%**（不含 blocked 的活动集 1440/8276=17.4%），均 ≤30%。
- 统计：T3 仅用 R2 train 4655 拟合；T1/T2 各用 train 320 拟合。统计哈希：T1 `6b7873fb…3d6e`、T2 `d4937084…a6f4`、T3 `91d7ec9e…21df`；不得复用旧统计。
- 特征/单位：mesh_node 15 维 = x/y/z (m) + Fx/Fy/Fz (N) + Mx/My/Mz (N·m) + 6 支座标志；beam_element 编码 18 维（真实 I/J 端 A/Ix/Iy/Iz、E/ν/UnitWeight、Length、CosX/Y/Z、beta、tapered）；plate_element 编码 9 维（厚度/材料/方向/类型）；标签 node_disp 6（m/rad）、beam_force 12（I/J 各 N/N·m）。
- 归一化：`arrays` 中的 mean/scale/kind 为冻结参数；连续坐标/设计特征 zscore，`zero_preserve_rms` 荷载保留零值，布尔/类别 preserve；标签 zscore。反变换 `x_phys = x_norm * scale + mean`；常量标签 scale=1、`constant_zero=true`，不做 epsilon 放大。
- 分片：`arrays/<experiment_role>/<design>.npz`，float32 归一化标签，按角色物理隔离；confirmation/blocked 默认加载器拒绝，benchmark/test 需显式开关；不从原始混合 NPZ 回退。
- Loader：`processed/v3_loader.py`。示例：
  ```python
  from v3_loader import V3Dataset
  ds = V3Dataset("processed", "T3", ["train"])
  g = ds[0]  # mesh_node.x (4770,15), beam_element.x (3477,18), plate_element.x (1792,9)
  # benchmark: allow_benchmark=True; confirmation/blocked: allow_controlled=True 仅在授权 QC 时
  ```
- 使用限制：主要模型只用 T3；T1/T2 为辅助历史资产，不与 T3 混池；benchmark 用于本轮基线比较，后续据此开发后不得再当独立确认；confirmation 留到方法与超参冻结；blocked 不建模/不评估；T3 R2 的 160 对新测试/开发、380 对新/历史近似相关保留披露，不称统计独立；原始响应仍以 raw 包为唯一真值，processed 数组为冻结变换视图。
- 本轮未训练/未评分；服务器与 Git 同步另行组织。数据文件不进 GitHub；仅 `data_spec.md` 允许纳入 Git。
- 本轮发布验收：`docs/research_reset_20261209/processed_v3_r2_release/`（R2 验证、loader smoke、统计复算、反变换、容量）。

## 1. 目标和唯一入口

主要模型只在T3上独立训练、验证和测试；T1/T2是统一格式的辅助历史数据，不与T3混池。本次最后补采仅T3。目标活动集T1=768、T2=768、T3=8704，总10240，T1+T2=15%，必须≤30%。统计按唯一case计，不按目录/重复副本计。

正式发布后目录（当前尚未迁移）：

```text
processed/
  data_spec.md                     # 唯一默认纳入Git的processed文件
  dataset_manifest.json            # 发布版本、文件hash、counts、READY状态
  T1/
    schema.json
    shared/                       # 几何/关系/单位与实体顺序
    designs/                      # 每设计一份结构属性
    loads/                        # 每荷载配置一份输入；亲缘组ID
    arrays/                       # 归一化响应分片，按设计/角色分片
    splits/{train,val,test,blocked}.jsonl
    stats/train_stats.json
  T2/                             # 同T1
  T3/
    schema.json
    shared/
    designs/
    loads/
    arrays/{train,val,test_benchmark,test_confirmation,blocked}/
    splits/train.jsonl
    splits/val_{design,load,joint}.jsonl
    splits/test_benchmark_{design,load,joint}.jsonl
    splits/test_confirmation_{design,load,joint}.jsonl
    splits/blocked.jsonl
    stats/train_stats.json
    provenance/{source_manifest,exposure_ledger,qc_summary}.json
```

均为可搬迁POSIX相对路径；外部唯一原始包通过显式RAW_ROOT+源manifest SHA引用，不写死Windows/服务器路径。输入、响应分片不逐case复制全图。拓扑间节点数不同，数组/ID分别存储，不以填零伪造同大小图。

## 2. 单位、输入和输出

- mesh：坐标m、六分量节点荷载N/N·m、六自由度支座状态；node_id显式存储，ID不是模型连续特征。
- beam：真实I/J节点、两端截面/材料、长度/方向、beta、变截面标志；保留端序与属性来源。
- plate：关联节点、材料/厚度/类型/方向等已核实输入。
- relations：mesh↔beam、mesh↔plate、结构连接；端点角色、连接属性、释放/主从等统一保存。特征“存在于数据”不等于每模型实际使用，模型特征清单须声明。
- 荷载坐标系显式Global/Nodal；不能把缺轴记录无条件当成Global。
- 输出：节点 `[N,6]` = dx/dy/dz (m)、rx/ry/rz (rad)；梁 `[B,12]` = I/J各Fx/Fy/Fz(N)、Mx/My/Mz(N·m)。梁端内力不是应力。
- 每case有design_id、field_id、pattern_group_id、source/run/QC/角色、sample_id及数据hash；未求解/缺失不补零。

## 3. 归一化与精度

所有统计只拟合对应拓扑train：T3训练3696格（实际发布数量以冻结manifest为准），不得读取val/test/blocked拟合。T1/T2各自统计，绝不共用T3尺度。

连续坐标/设计特征按train统计；有符号荷载用训练zero-preserve RMS等显式变换，固定不随batch/样本目标改变；支持/类型标志不做无意义zscore。输出按训练mean/effective_std归一化；常量分量记录mask与安全尺度，物理零与归一化零区别明确。统计公式、权重、列顺序、epsilon、hash写入train_stats.json。

唯一源保留float64物理值；模型输入/normalized标签视图使用float32并做反变换误差检查。无损原始精度不靠复制多个完整包保持。POD、树模型预处理、额外坐标编码等仅从train拟合，另存适配器身份，不覆盖公共统计。

## 4. T3角色计划

68设计：44train、10val、6benchmark、8confirmation；128配置：84train、24val、10benchmark、10confirmation。

| role | cases |
|---|---:|
| train | 3696 |
| val-design/load/joint | 840/1056/240 |
| test-benchmark-design/load/joint | 504/440/60 |
| test-confirmation-design/load/joint | 672/440/80 |
| blocked cross-cells | 676 |
| 总计 | 8704 |

字段比例、反号/幅值近重复、空间亲缘整组隔离。新测试设计/模式不得在训练或验证出现。旧64荷载场和旧48设计已有开发暴露，不能重新命名成独立最终测试。原A/LG仅作历史诊断，不自动进入活动训练集。

benchmark用于本轮基线比较并可供后续开发分析；据其结果优化之后，它不再是新方法的独立确认。confirmation此次一并采齐/QC封存，方法和超参冻结后统一开启，用于最后结论；不因某模型结果好坏替换样本。两者同属test但必须分表，不混成一个总分。

## 5. 评估与训练契约

最大200epochs、验证早停，默认patience15；每seed选验证指标最优的epoch checkpoint评估测试，不取最后epoch、不取test最优epoch。“batch”如果指mini-batch，不是选checkpoint的单位。

验证主指标固定为design/load/joint三切片等权、两任务各0.5、任务内分量等权、每图等权的normalized MSE；同时记录图数等权版本但不得混称同指标。测试分别给新设计、新荷载、joint，及18物理MAE/RMSE、均值±seed SD、每seed配对差。不能用联合均值掩盖任一主任务失败。

默认seeds20261117/18/19；模型超参只按val且每模型固定搜索预算。树/闭式模型没有epoch，另报迭代/树数/求解设置，确定性模型不伪造三次独立随机结果。所有主要模型使用同一T3manifest，不能各挑训练子集。

## 6. 发布验收与Git

RELEASED须满足：唯一ID/矩阵计数/角色互斥、组级泄漏检查、原始输入标签映射、范围/QC、train-only统计、归一化/反变换、统一loader及一个旧训练case的路径等价、CPU/GPU小验收、文件SHA、峰值预算均通过。最终填入实际count/样本hash/schema/stats/源版本；若计划计数调整先修正文档，不能伪称现在已完成。

`data_spec.md`纳入Git；NPZ、原始响应、模型、上传包和数据清单默认本地/受控传输。`.gitignore`仅放行该文件；本轮未git add/commit/push。文档可公开前再核实路径/设计信息公开许可，不把大量数据上传GitHub。

## 7. 2026-12-09离线输入复核状态

上述角色数量与matrix_8704.csv一致，输入manifest SHA256 `716c3e5e4cb148457030fc3dfc639e115082f96e9a18cf5b1de426042e63d2a0`。该输入绑定已用于完成采集；最终采集主索引SHA为`e7e795ac45e52e8a12ad58bfe0ee061f523cb82bcd1924c487216e9d42560744`。统计未拟合，processed尚未发布，不能训练。两套测试各五族一空间组；160对新测试/开发及380对新/历史描述性近似相关保留，不声称所有模式统计独立。节点按实际4770个非连续ID显式映射，禁止range(1,4771)代替全集。现场核验结果及限定坐标等价证据随原始数据移交；不将此结论推广到其它版本/有局部轴的模型。
