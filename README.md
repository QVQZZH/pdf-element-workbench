---
title: PDF Element Extraction Workbench
emoji: 📄
colorFrom: blue
colorTo: indigo
sdk: docker
app_port: 7860
pinned: false
---

# PDF 智能要素提取与高亮工作台（方案 A）

面向**多页商业合同、招标文件（数字版 / 扫描件 / 混合版）**的极速动态要素提取与 PDF 回写标注系统。

## 核心能力

1. **左工作台 + 右 PDF 双栏交互**：左侧自由配置任意多个提取字段（支持说明/排除项、批量粘贴、场景模板与增量提取），右侧实时展示 PDF 与精确到字词的彩色高亮。
2. **动态“找要素”与多金额冲突消歧**：通过「字段意图扩展 → 结构/目录路由 + BM25 + 可选瞬时内存向量与 Reranker → 同类字段分组联合抽取 → 金额大小写一致性校验」，有效区分合同总金额、预算金额、最高限价、保证金与分项单价，并支持展开备选证据一键切换。
3. **页级双轨解析与复杂扫描表格按需精析**：数字页由 PyMuPDF 毫秒级直提（零 OCR），扫描页走轻量 OCR，仅对命中的复杂扫描报价表按需走 `VL 视觉 → MinerU 单页 → 2D 空间表格对齐` 精析。
4. **首页新增摘要页 + 原页固化高亮导出**：一键生成交付版 PDF，首页新增矢量排版《关键要素提取摘要》（如 `合同总金额：1,280,000.00元  P31`，点击 `P31` 直接跳转对应高亮处），通过 PDF Page Labels 保持原书页码不偏移。
5. **工作台内置 OpenAI 兼容模型配置**：点击顶部「模型配置」即可随时切换本地 vLLM / Qwen / Ollama / 阿里云百炼 / DeepSeek 等 OpenAI 兼容接口并一键测试连通性；同时内置「本地快速试跑模式」方便零依赖体验全流程。

---

## 一键部署到 Hugging Face Spaces（0 元、免绑信用卡）

本项目根目录已内置 **Hugging Face Spaces Docker SDK 单容器 `Dockerfile`**（默认暴露 `7860` 端口、非 root 运行、内置思源黑体中文字库与前端静态资源）：

1. 登录 [Hugging Face Spaces](https://huggingface.co/new-space)，填写 Space 名称，SDK 选择 **Docker（Blank）**，硬件选择免费的 **CPU basic (2 vCPU · 16 GB RAM · Free)**，点击创建。
2. 将本 GitHub 仓库同步/推送至新建的 Space 仓库（或直接用下面 3 行命令镜像推送）：
   ```bash
   git clone https://github.com/<你的用户名>/pdf-element-workbench.git
   cd pdf-element-workbench
   git push https://huggingface.co/spaces/<你的HF用户名>/<你的Space名> main --force
   ```
3. 等待约 2~3 分钟自动构建完成后，即可获得永久免费的 `https://<你的HF用户名>-<你的Space名>.hf.space` 外网访问链接！
   - 默认以「本地试跑模式」启动，打开即可直接上传 PDF 或点「加载 10 页示例合同」测试；
   - 点击右上角「模型配置」可随时切回 **OpenAI 兼容大模型**（如阿里云百炼、DeepSeek 或你暴露的外网 Qwen API）。

---

## 本地开发 / Docker Compose 部署

### 单容器一键运行（本地或任意云服务器）

```bash
docker build -t pdf-workbench .
docker run -d -p 7860:7860 --name pdf-workbench pdf-workbench
```

### Docker Compose（含可选本地 GPU 模型服务 `vLLM + Embedding + Reranker`）

```bash
cp .env.example .env
# 仅起工作台（对接已有 Qwen / MinerU）：
docker compose up -d --build
# 连同本地 GPU 模型服务一起启动：
docker compose --profile gpu up -d --build
```
