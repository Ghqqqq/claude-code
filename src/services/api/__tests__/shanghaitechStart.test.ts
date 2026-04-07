import { afterEach, describe, expect, test } from 'bun:test'
import {
  SAFE_ENV_VARS,
  isProviderManagedEnvVar,
} from '../../../utils/managedEnvConstants.js'
import { createAssistantMessage, createUserMessage } from '../../../utils/messages.js'
import { getAPIProvider } from '../../../utils/model/providers.js'
import {
  buildShanghaiTechInput,
  parseShanghaiTechResponse,
  parseShanghaiTechStreamLine,
} from '../shanghaitechStart.js'

const ORIGINAL_ENV = { ...process.env }

afterEach(() => {
  for (const key of Object.keys(process.env)) {
    if (!(key in ORIGINAL_ENV)) {
      delete process.env[key]
    }
  }
  for (const [key, value] of Object.entries(ORIGINAL_ENV)) {
    process.env[key] = value
  }
})

describe('provider selection', () => {
  test('selects shanghaitechStart when CLAUDE_CODE_USE_SHANGHAITECH_START is set', () => {
    process.env.CLAUDE_CODE_USE_SHANGHAITECH_START = '1'
    delete process.env.CLAUDE_CODE_USE_BEDROCK
    delete process.env.CLAUDE_CODE_USE_VERTEX
    delete process.env.CLAUDE_CODE_USE_FOUNDRY

    expect(getAPIProvider()).toBe('shanghaitechStart')
  })

  test('preserves shanghaitech provider env vars in managed env checks', () => {
    expect(isProviderManagedEnvVar('CLAUDE_CODE_USE_SHANGHAITECH_START')).toBe(
      true,
    )
    expect(isProviderManagedEnvVar('SHANGHAITECH_START_URL')).toBe(true)
    expect(isProviderManagedEnvVar('GENAI_API_KEY')).toBe(true)
    expect(SAFE_ENV_VARS.has('CLAUDE_CODE_USE_SHANGHAITECH_START')).toBe(true)
    expect(SAFE_ENV_VARS.has('GENAI_API_KEY')).toBe(false)
  })
})

describe('ShanghaiTech request translation', () => {
  test('builds input items from system, user, assistant function call, and tool result messages', () => {
    const assistantWithToolCall = createAssistantMessage({
      content: [
        {
          type: 'tool_use',
          id: 'call_echo_1',
          name: 'echo',
          input: { text: 'hello' },
        },
      ] as any,
    })

    const toolResult = createUserMessage({
      content: [
        {
          type: 'tool_result',
          tool_use_id: 'call_echo_1',
          content: 'hello',
          is_error: false,
        },
      ] as any,
    })

    const input = buildShanghaiTechInput({
      systemPrompt: ['You are a coding assistant.'],
      messages: [
        createUserMessage({ content: 'say hello' }),
        assistantWithToolCall,
        toolResult,
      ],
    })

    expect(input).toEqual([
      { role: 'system', content: 'You are a coding assistant.' },
      { role: 'user', content: 'say hello' },
      {
        type: 'function_call',
        call_id: 'call_echo_1',
        name: 'echo',
        arguments: '{"text":"hello"}',
      },
      {
        type: 'function_call_output',
        call_id: 'call_echo_1',
        output: 'hello',
      },
    ])
  })
})

describe('ShanghaiTech response parsing', () => {
  test('parses non-stream function_call output into local tool call metadata', () => {
    const parsed = parseShanghaiTechResponse({
      id: 'resp_123',
      model: 'gpt-5.3-codex',
      usage: {
        input_tokens: 10,
        output_tokens: 5,
        total_tokens: 15,
      },
      output: [
        {
          type: 'function_call',
          call_id: 'call_echo_1',
          name: 'echo',
          arguments: '{"text":"hello"}',
        },
      ],
    })

    expect(parsed.requestId).toBe('resp_123')
    expect(parsed.toolCalls).toEqual([
      {
        callId: 'call_echo_1',
        name: 'echo',
        argumentsJson: '{"text":"hello"}',
      },
    ])
  })

  test('parses streamed text chunks from the gateway SSE format', () => {
    expect(
      parseShanghaiTechStreamLine(
        'data:{"choices":[{"delta":{"content":"hello"}}]}',
      ),
    ).toEqual({ textDelta: 'hello' })
  })
})
