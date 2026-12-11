# 项目架构图

![项目架构](project_architecture.png)

矢量版本：[project_architecture.svg](project_architecture.svg)。

本图依据 EpilepsyAgent-old-fault 当前代码绘制，表示已实现的代码结构，不表示训练已完成或模型效果已验证。数据参数取默认配置；训练协议与专家集合可配置。定位、发作类型分类及严重程度评估只有接口，未实现模型能力。

源码依据：

- `infer.py`、`agent/react.py`、`agent/context.py`、`agent/evidence.py`、`agent/logging.py`：会话、工具循环、证据校验和输出。
- `tools/registry.py`、`tools/seizure_prediction.py`、`tools/classification.py`、`tools/localization.py`、`tools/severity.py`：工具执行与能力边界。
- `epilepsy/runtime/predictor.py`：checkpoint 加载、输入预处理和预测结果。
- `epilepsy/models/factory.py`、`epilepsy/models/moe.py`：五专家构建、embedding 路由与预测加权融合。
- `train.py`、`epilepsy/training/folds.py`、`epilepsy/training/engine.py`、`configs/epilepsy_config.json`：独立专家训练、路由训练及配置。
