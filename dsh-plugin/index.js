/**
 * dsh-tool-paper-qa — 论文阅读问答工具（薄壳，调本地 paper-qa 后端）。
 *
 * 提供五个模型可见工具：
 * - paper_upload：把本地 PDF 上传到论文知识库
 * - paper_list：列出知识库中的论文
 * - paper_ask：向知识库提问，返回带 [第X页] 页码引用的回答（可核验）
 * - paper_note：生成四段式结构化笔记（动机/方法/结果/局限，每句带页码）
 * - paper_remove：从知识库移除一篇论文（PDF 移到可恢复目录）
 *
 * 后端默认地址 http://127.0.0.1:8000，可通过插件配置 baseUrl 覆盖。
 */

import { readFile } from 'node:fs/promises'
import { basename } from 'node:path'

import z from '@deepseek-ai/schemastery'
import { defineTool } from '@deepseek-ai/dsh-tools'

export const name = 'tool-paper-qa'
export const inject = ['tools']

const DEFAULT_BASE_URL = 'http://127.0.0.1:8000'

export const Config = z.object({
  baseUrl: z.string().default(DEFAULT_BASE_URL),
})

async function fetchJson(baseUrl, path, signal) {
  const resp = await fetch(baseUrl + path, { signal })
  if (!resp.ok) {
    throw new Error(`paper-qa 后端响应异常（HTTP ${resp.status}），请确认 webapp.py 正在运行`)
  }
  return resp.json()
}

async function postJson(baseUrl, path, body, signal) {
  const resp = await fetch(baseUrl + path, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body),
    signal,
  })
  if (!resp.ok) {
    throw new Error(`paper-qa 后端响应异常（HTTP ${resp.status}），请确认 webapp.py 正在运行`)
  }
  return resp
}

/** 解析 SSE 流（data: {json}\n\n），把事件按类型分发给处理函数。 */
async function consumeSse(baseUrl, path, body, handlers, signal) {
  const resp = await postJson(baseUrl, path, body, signal)
  const raw = await resp.text()
  for (const line of raw.split('\n')) {
    if (!line.startsWith('data: ')) continue
    let obj
    try {
      obj = JSON.parse(line.slice(6))
    } catch {
      continue
    }
    if (obj.type === 'error') throw new Error(obj.text)
    const handler = handlers[obj.type]
    if (handler) handler(obj)
  }
}

async function paperAsk(baseUrl, question, paper, signal) {
  let answer = ''
  const sources = []
  await consumeSse(
    baseUrl,
    '/ask',
    { question, scope: paper ?? null },
    {
      token: (o) => { answer += o.text },
      chunks: (o) => {
        for (const c of o.chunks) {
          sources.push(`· ${c.doc}${c.page ? ` · 第${c.page}页` : ''}`)
        }
      },
    },
    signal,
  )
  if (!answer.trim()) throw new Error('paper-qa 后端没有返回回答')
  return answer.trim() + (sources.length > 0 ? `\n\n引用来源：\n${sources.join('\n')}` : '')
}

async function paperNote(baseUrl, paper, signal) {
  const sections = []
  let current = null
  await consumeSse(
    baseUrl,
    '/note',
    { name: paper },
    {
      note_header: (o) => {
        current = []
        sections.push([o.section, current])
      },
      note_token: (o) => {
        if (current) current.push(o.text)
      },
    },
    signal,
  )
  if (sections.length === 0) throw new Error('paper-qa 后端没有返回笔记')
  return sections.map(([title, parts]) => `## ${title}\n${parts.join('').trim()}`).join('\n\n')
}

async function paperUpload(baseUrl, filePath, signal) {
  const data = await readFile(filePath)
  const form = new FormData()
  form.append('file', new Blob([data], { type: 'application/pdf' }), basename(filePath))
  const resp = await fetch(baseUrl + '/upload', { method: 'POST', body: form, signal })
  const result = await resp.json()
  if (result.error) throw new Error(result.error)
  return `✅ 已上传 ${result.name}：${result.pages} 页 / ${result.chunks} 块。向量索引在后台建立（约 1 分钟），期间即可用关键词提问。`
}

export function apply(ctx, config) {
  const baseUrl = config.baseUrl ?? DEFAULT_BASE_URL

  ctx.tools.register(defineTool({
    name: 'paper_upload',
    description:
      '把一篇论文 PDF 上传到本地论文知识库。当用户提供论文文件路径并要求阅读、分析、总结该论文时，'
      + '先调用本工具。file_path 必须是本地绝对路径。上传后可用 paper_ask 提问、paper_note 生成笔记。',
    parameters: {
      file_path: {
        type: 'string',
        required: true,
        description: '本地 PDF 文件的绝对路径，例如 C:\\papers\\paper.pdf',
      },
    },
    output: {
      schema: { type: 'string' },
      render: (_args, value) => [{ type: 'text', text: value }],
    },
    timeoutMs: 60_000,
    async execute(args, exec) {
      return paperUpload(baseUrl, args.file_path, exec.signal)
    },
  }))

  ctx.tools.register(defineTool({
    name: 'paper_list',
    description:
      '列出论文知识库中已上传的论文。当用户问「有哪些论文」或回答前需要确认论文名时使用。',
    parameters: {},
    output: {
      schema: { type: 'string' },
      render: (_args, value) => [{ type: 'text', text: value }],
    },
    timeoutMs: 30_000,
    async execute(_args, exec) {
      const data = await fetchJson(baseUrl, '/papers', exec.signal)
      if (!data.papers || data.papers.length === 0) {
        return '知识库中还没有论文，请先用 paper_upload 上传 PDF。'
      }
      return `知识库中的论文：\n${data.papers.map((p, i) => `${i + 1}. ${p}`).join('\n')}`
    },
  }))

  ctx.tools.register(defineTool({
    name: 'paper_ask',
    description:
      '向论文知识库提问。回答基于论文原文，每个结论后标注 [第X页] 页码引用，可翻原文核对，不会编造。'
      + '当用户就某篇论文提问（如方法、数据集、实验结果、局限）时使用。'
      + 'paper 参数传论文名可限定只检索该篇（用 paper_list 查准确名称）；不传则检索全部论文，'
      + '此时问题里应点明论文名。多篇对比可反复调用本工具后归纳。'
      + '调用纪律：把要问的要点合并进一次调用，严禁为同一问题拆成多个子问题重复调用；'
      + '获得结果后直接组织回答，除非结果明显缺失否则不要再次调用。',
    parameters: {
      question: {
        type: 'string',
        required: true,
        description: '要问的问题，例如「这篇论文的数据集是在哪里收集的？」',
      },
      paper: {
        oneOf: [{ type: 'string' }, { type: 'null' }],
        description: '可选：限定检索的论文文件名（与 paper_list 输出一致）。null 表示全部论文。',
      },
    },
    output: {
      schema: { type: 'string' },
      render: (_args, value) => [{ type: 'text', text: value }],
    },
    timeoutMs: 120_000,
    async execute(args, exec) {
      return paperAsk(baseUrl, args.question, args.paper, exec.signal)
    },
  }))

  ctx.tools.register(defineTool({
    name: 'paper_remove',
    description:
      '从论文知识库移除一篇论文（清理索引，PDF 移到可恢复目录）。'
      + '仅当用户明确要求删除/移除某篇论文时使用；执行前应先向用户确认。',
    parameters: {
      paper: {
        type: 'string',
        required: true,
        description: '要移除的论文文件名（与 paper_list 输出一致）。',
      },
    },
    output: {
      schema: { type: 'string' },
      render: (_args, value) => [{ type: 'text', text: value }],
    },
    timeoutMs: 30_000,
    async execute(args, exec) {
      const resp = await fetch(baseUrl + '/delete', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ name: args.paper }),
        signal: exec.signal,
      })
      const result = await resp.json()
      if (result.error) throw new Error(result.error)
      return `✅ 已移除 ${result.removed}（清理 ${result.chunks} 段）。PDF 已移到 papers_deleted/ 可恢复。`
    },
  }))

  ctx.tools.register(defineTool({
    name: 'paper_note',
    description:
      '为一篇论文生成四段式结构化笔记（动机/方法/结果/局限），每个事实性陈述后带 [第X页] 页码引用，'
      + '以 Markdown 输出。仅当用户明确要求"生成笔记/总结成笔记"时使用；'
      + '普通问答一律用 paper_ask，不要同时调用本工具。',
    parameters: {
      paper: {
        type: 'string',
        required: true,
        description: '论文文件名（与 paper_list 输出一致）。',
      },
    },
    output: {
      schema: { type: 'string' },
      render: (_args, value) => [{ type: 'text', text: value }],
    },
    timeoutMs: 180_000,
    async execute(args, exec) {
      return paperNote(baseUrl, args.paper, exec.signal)
    },
  }))
}
