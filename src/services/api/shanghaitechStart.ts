import type {
  BetaContentBlock,
  BetaContentBlockParam,
  BetaToolUnion,
  BetaUsage,
} from '@anthropic-ai/sdk/resources/beta/messages/messages.mjs'
import type {
  AssistantMessage,
  Message,
  UserMessage,
} from '../../types/message.js'
import { createAssistantMessage } from '../../utils/messages.js'

type ShanghaiTechInputItem =
  | { role: 'system' | 'user' | 'assistant'; content: string }
  | {
      type: 'function_call'
      call_id: string
      name: string
      arguments: string
    }
  | {
      type: 'function_call_output'
      call_id: string
      output: string
    }

type ShanghaiTechFunctionTool = {
  type: 'function'
  name: string
  description: string
  parameters: Record<string, unknown>
}

type ShanghaiTechToolChoice =
  | 'auto'
  | 'required'
  | { type: 'function'; name: string }

type ShanghaiTechResponse = {
  id?: string
  model?: string
  usage?: {
    input_tokens?: number
    output_tokens?: number
    total_tokens?: number
  }
  output?: Array<Record<string, unknown>>
}

type ParsedShanghaiTechToolCall = {
  callId: string
  name: string
  argumentsJson: string
}

type ParsedShanghaiTechResponse = {
  requestId?: string
  model?: string
  usage: BetaUsage
  stopReason: 'end_turn' | 'tool_use' | 'max_tokens'
  text: string
  toolCalls: ParsedShanghaiTechToolCall[]
}

type ParsedStreamLine =
  | { textDelta: string }
  | { done: true }
  | null

function isTextBlock(
  block: BetaContentBlockParam,
): block is BetaContentBlockParam & { type: 'text'; text: string } {
  return block.type === 'text' && typeof block.text === 'string'
}

function stringifyContent(value: unknown): string {
  if (typeof value === 'string') {
    return value
  }
  if (Array.isArray(value)) {
    return value
      .map(item => {
        if (
          item &&
          typeof item === 'object' &&
          'type' in item &&
          (item as { type?: unknown }).type === 'text' &&
          'text' in item &&
          typeof (item as { text?: unknown }).text === 'string'
        ) {
          return (item as { text: string }).text
        }
        return JSON.stringify(item)
      })
      .join('\n')
  }
  if (value === undefined || value === null) {
    return ''
  }
  return typeof value === 'object' ? JSON.stringify(value) : String(value)
}

function flattenMessageContent(message: Message): ShanghaiTechInputItem[] {
  if (message.type !== 'user' && message.type !== 'assistant') {
    return []
  }

  const content = message.message.content
  if (typeof content === 'string') {
    return content.trim()
      ? [{ role: message.type, content }]
      : []
  }
  if (!Array.isArray(content)) {
    return []
  }

  const items: ShanghaiTechInputItem[] = []
  const textParts: string[] = []

  for (const block of content) {
    switch (block.type) {
      case 'text':
        if (block.text.trim()) {
          textParts.push(block.text)
        }
        break
      case 'tool_use':
        items.push({
          type: 'function_call',
          call_id: block.id,
          name: block.name,
          arguments: JSON.stringify(block.input ?? {}),
        })
        break
      case 'tool_result':
        items.push({
          type: 'function_call_output',
          call_id: block.tool_use_id,
          output: stringifyContent(block.content),
        })
        break
      default:
        break
    }
  }

  if (textParts.length > 0) {
    items.unshift({
      role: message.type === 'assistant' ? 'assistant' : 'user',
      content: textParts.join('\n\n'),
    })
  }

  return items
}

export function buildShanghaiTechInput({
  systemPrompt,
  messages,
}: {
  systemPrompt: readonly string[]
  messages: Message[]
}): ShanghaiTechInputItem[] {
  return [
    ...systemPrompt
      .map(content => content.trim())
      .filter(Boolean)
      .map(
        content =>
          ({
            role: 'system',
            content,
          }) satisfies ShanghaiTechInputItem,
      ),
    ...messages.flatMap(flattenMessageContent),
  ]
}

export function sanitizeShanghaiTechTools(
  tools: BetaToolUnion[],
): ShanghaiTechFunctionTool[] {
  return tools.flatMap(tool => {
    if (!tool || typeof tool !== 'object') {
      return []
    }

    const candidate = tool as unknown as Record<string, unknown>
    const name =
      typeof candidate.name === 'string' ? candidate.name : undefined
    const description =
      typeof candidate.description === 'string' ? candidate.description : ''
    const parameters =
      candidate.input_schema &&
      typeof candidate.input_schema === 'object' &&
      !Array.isArray(candidate.input_schema)
        ? { ...(candidate.input_schema as Record<string, unknown>) }
        : undefined

    if (!name || !parameters) {
      return []
    }

    return [
      {
        type: 'function',
        name,
        description,
        parameters,
      },
    ]
  })
}

export function mapShanghaiTechToolChoice(
  toolChoice:
    | { type?: string; name?: string }
    | undefined,
): ShanghaiTechToolChoice | undefined {
  if (!toolChoice) {
    return undefined
  }
  if (toolChoice.type === 'tool' && toolChoice.name) {
    return {
      type: 'function',
      name: toolChoice.name,
    }
  }
  if (toolChoice.type === 'any') {
    return 'required'
  }
  return 'auto'
}

export function parseShanghaiTechResponse(
  response: ShanghaiTechResponse,
): ParsedShanghaiTechResponse {
  const textParts: string[] = []
  const toolCalls: ParsedShanghaiTechToolCall[] = []

  for (const item of response.output ?? []) {
    if (!item || typeof item !== 'object') {
      continue
    }
    if (
      item.type === 'function_call' &&
      typeof item.call_id === 'string' &&
      typeof item.name === 'string'
    ) {
      toolCalls.push({
        callId: item.call_id,
        name: item.name,
        argumentsJson:
          typeof item.arguments === 'string'
            ? item.arguments
            : JSON.stringify(item.arguments ?? {}),
      })
      continue
    }

    if (
      item.type === 'message' &&
      Array.isArray(item.content)
    ) {
      for (const block of item.content) {
        if (
          block &&
          typeof block === 'object' &&
          'type' in block &&
          (block as { type?: unknown }).type === 'output_text' &&
          'text' in block &&
          typeof (block as { text?: unknown }).text === 'string'
        ) {
          textParts.push((block as { text: string }).text)
        }
      }
    }
  }

  const usage: BetaUsage = {
    input_tokens: response.usage?.input_tokens ?? 0,
    output_tokens: response.usage?.output_tokens ?? 0,
    cache_creation_input_tokens: 0,
    cache_read_input_tokens: 0,
  } as BetaUsage

  return {
    requestId: response.id,
    model: response.model,
    usage,
    stopReason: toolCalls.length > 0 ? 'tool_use' : 'end_turn',
    text: textParts.join(''),
    toolCalls,
  }
}

export function parseShanghaiTechStreamLine(
  line: string,
): ParsedStreamLine {
  if (!line.startsWith('data:')) {
    return null
  }

  const payload = line.slice('data:'.length).trim()
  if (!payload) {
    return null
  }
  if (payload === '[DONE]') {
    return { done: true }
  }

  let parsed: unknown
  try {
    parsed = JSON.parse(payload)
  } catch {
    return null
  }

  if (
    parsed &&
    typeof parsed === 'object' &&
    'choices' in parsed &&
    Array.isArray((parsed as { choices?: unknown }).choices)
  ) {
    const textDelta = (parsed as {
      choices: Array<{ delta?: { content?: unknown } }>
    }).choices[0]?.delta?.content
    if (typeof textDelta === 'string' && textDelta.length > 0) {
      return { textDelta }
    }
  }

  if (
    parsed &&
    typeof parsed === 'object' &&
    'type' in parsed &&
    (parsed as { type?: unknown }).type === 'response.output_text.delta' &&
    'delta' in parsed &&
    typeof (parsed as { delta?: unknown }).delta === 'string'
  ) {
    return { textDelta: (parsed as { delta: string }).delta }
  }

  return null
}

function ensureShanghaiTechUrl(): string {
  const url =
    process.env.SHANGHAITECH_START_URL ?? process.env.ANTHROPIC_BASE_URL
  if (!url) {
    throw new Error(
      'ShanghaiTech provider requires SHANGHAITECH_START_URL or ANTHROPIC_BASE_URL',
    )
  }
  return url
}

function ensureShanghaiTechApiKey(): string {
  const apiKey = process.env.GENAI_API_KEY ?? process.env.ANTHROPIC_API_KEY
  if (!apiKey) {
    throw new Error(
      'ShanghaiTech provider requires GENAI_API_KEY or ANTHROPIC_API_KEY',
    )
  }
  return apiKey
}

export async function createShanghaiTechAssistantMessage({
  model,
  systemPrompt,
  messages,
  tools,
  toolChoice,
  signal,
}: {
  model: string
  systemPrompt: readonly string[]
  messages: Message[]
  tools: BetaToolUnion[]
  toolChoice?: { type?: string; name?: string }
  signal: AbortSignal
}): Promise<{
  assistantMessage: AssistantMessage
  requestId?: string
  usage: BetaUsage
  stopReason: 'end_turn' | 'tool_use' | 'max_tokens'
  responseHeaders: Headers
  rawResponse: ShanghaiTechResponse
}> {
  const response = await fetch(ensureShanghaiTechUrl(), {
    method: 'POST',
    headers: {
      Authorization: `Bearer ${ensureShanghaiTechApiKey()}`,
      'Content-Type': 'application/json',
    },
    body: JSON.stringify({
      model,
      input: buildShanghaiTechInput({ systemPrompt, messages }),
      tools: sanitizeShanghaiTechTools(tools),
      ...(mapShanghaiTechToolChoice(toolChoice) && {
        tool_choice: mapShanghaiTechToolChoice(toolChoice),
      }),
      stream: false,
    }),
    signal,
  })

  if (!response.ok) {
    const body = await response.text()
    throw new Error(
      `ShanghaiTech provider request failed: ${response.status} ${response.statusText}${body ? ` - ${body}` : ''}`,
    )
  }

  const rawResponse = (await response.json()) as ShanghaiTechResponse
  const parsed = parseShanghaiTechResponse(rawResponse)
  return {
    assistantMessage: createAssistantMessage({
      content:
        parsed.toolCalls.length > 0
          ? parsed.toolCalls.map(
              toolCall =>
                ({
                  type: 'tool_use',
                  id: toolCall.callId,
                  name: toolCall.name,
                  input: JSON.parse(toolCall.argumentsJson),
                }) as unknown as BetaContentBlock,
            )
          : parsed.text,
      usage: parsed.usage,
    }),
    requestId: parsed.requestId,
    usage: parsed.usage,
    stopReason: parsed.stopReason,
    responseHeaders: response.headers,
    rawResponse,
  }
}

export function createShanghaiTechSideQueryMessage(
  response: ShanghaiTechResponse,
): {
  content: BetaContentBlock[]
  model: string
  stop_reason: 'end_turn' | 'tool_use' | 'max_tokens'
  usage: BetaUsage
  _request_id?: string
} {
  const parsed = parseShanghaiTechResponse(response)
  const content: BetaContentBlock[] =
    parsed.toolCalls.length > 0
      ? parsed.toolCalls.map(
          toolCall =>
            ({
              type: 'tool_use',
              id: toolCall.callId,
              name: toolCall.name,
              input: JSON.parse(toolCall.argumentsJson),
            }) as unknown as BetaContentBlock,
        )
      : [
          {
            type: 'text',
            text: parsed.text,
            citations: [],
          } as unknown as BetaContentBlock,
        ]

  return {
    content,
    model: parsed.model ?? '',
    stop_reason: parsed.stopReason,
    usage: parsed.usage,
    ...(parsed.requestId ? { _request_id: parsed.requestId } : {}),
  }
}

export async function requestShanghaiTechSideQuery({
  model,
  systemPrompt,
  messages,
  tools,
  toolChoice,
  signal,
}: {
  model: string
  systemPrompt: readonly string[]
  messages: Message[]
  tools: BetaToolUnion[]
  toolChoice?: { type?: string; name?: string }
  signal?: AbortSignal
}) {
  const response = await fetch(ensureShanghaiTechUrl(), {
    method: 'POST',
    headers: {
      Authorization: `Bearer ${ensureShanghaiTechApiKey()}`,
      'Content-Type': 'application/json',
    },
    body: JSON.stringify({
      model,
      input: buildShanghaiTechInput({ systemPrompt, messages }),
      tools: sanitizeShanghaiTechTools(tools),
      ...(mapShanghaiTechToolChoice(toolChoice) && {
        tool_choice: mapShanghaiTechToolChoice(toolChoice),
      }),
      stream: false,
    }),
    signal,
  })

  if (!response.ok) {
    const body = await response.text()
    throw new Error(
      `ShanghaiTech side query failed: ${response.status} ${response.statusText}${body ? ` - ${body}` : ''}`,
    )
  }

  const rawResponse = (await response.json()) as ShanghaiTechResponse
  return createShanghaiTechSideQueryMessage(rawResponse)
}
