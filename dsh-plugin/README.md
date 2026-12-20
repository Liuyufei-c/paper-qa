# dsh-tool-paper-qa

DeepSeek Harness 插件:论文阅读问答(薄壳,调用本地 paper-qa 后端)。

提供五个模型可见工具:`paper_upload`(上传 PDF)、`paper_list`(列出论文)、`paper_ask`(带 [第X页] 页码引用的问答)、`paper_note`(四段式结构化笔记)、`paper_remove`(移除论文)。

## 安装

前置:Python SDK 已装(`deepseek-harness-sdk`)、Node.js ≥18、pnpm。

```powershell
# 1. 安装 pnpm(只有执行插件安装命令时需要)
npm install -g pnpm

# 2. 启动 paper-qa 后端(另一个终端,保持在插件使用期间运行)
cd C:\Users\刘雨菲\Desktop\paper-qa
.venv\Scripts\python.exe webapp.py

# 3. 把插件装进 sdk-minimal profile
$env:DSH_HOME = "C:\work\example-dsh-home"   # 换成你的 dsh home
dsh --profile sdk-minimal --dump-default-config | Out-Null
dsh plugin --profile sdk-minimal add file:C:/Users/刘雨菲/Desktop/paper-qa/dsh-plugin
```

## 挂载工具

插件自带 `dsh.bundle` 层(内置 `cordis.patch.yml`),安装后自动挂载,无需手写 patch。
如需改后端地址,编辑 bundle 内的 `cordis.patch.yml` 的 `config.baseUrl` 后重装。

## 使用

```powershell
# 用自定义系统提示词运行(告诉模型何时用 paper-qa 工具,并约束调用纪律)
$env:DSH_SYSTEM_PROMPT = "你是论文阅读助手。规则:1. 用户问论文内容时,直接用 paper_ask 一次性问清(要点合并进一次调用),严禁为同一问题拆成多个子问题重复调用;2. 仅在用户明确要求生成笔记时用 paper_note,普通问答不要调用它;3. 回答简洁准确优先,带 [第X页] 页码引用,不要过度展开;4. 用户问题已含论文名时直接调工具,不必先 paper_list。"

python python/sdk/examples/minimal.py `
  --workspace C:\work\disposable-workspace `
  --dsh-home C:\work\example-dsh-home `
  --session-id paper-demo-001 `
  "读一下 C:\Users\刘雨菲\Desktop\paper-qa\papers\journal.pone.0261870.pdf,总结它的方法和局限"
```

模型会依次调用 `paper_upload` → `paper_ask` / `paper_note`,把带页码引用的结果转述给用户。

## 说明

- 后端需保持运行(`webapp.py`),插件只是参数转发壳,所有检索/引用逻辑都在 paper-qa 后端;
- 首次调用后向量索引在后台建立(~1 分钟),期间关键词提问立即可用(渐进索引);
- 工具超时:upload 60s / list 30s / ask 120s / note 180s。
