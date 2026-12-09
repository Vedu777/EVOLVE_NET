import { afterEach, describe, expect, it, vi } from 'vitest'
import { api } from './api'

afterEach(() => vi.unstubAllGlobals())

describe('FastAPI request helper', () => {
  it('adds a bearer token and decodes a successful JSON response', async () => {
    const fetchMock = vi.fn().mockResolvedValue(new Response(JSON.stringify({ status: 'ready' }), { status: 200 }))
    vi.stubGlobal('fetch', fetchMock)
    await expect(api('/ready', {}, 'secret-token')).resolves.toEqual({ status: 'ready' })
    expect(fetchMock.mock.calls[0][1].headers.get('Authorization')).toBe('Bearer secret-token')
  })

  it('turns API errors into a user-readable ApiError', async () => {
    vi.stubGlobal('fetch', vi.fn().mockResolvedValue(new Response(JSON.stringify({ detail: 'Dataset not found' }), { status: 404 })))
    await expect(api('/api/v1/datasets/nope')).rejects.toEqual(expect.objectContaining({ message: 'Dataset not found', status: 404 }))
  })

  it('supports empty 204 worker claim responses', async () => {
    vi.stubGlobal('fetch', vi.fn().mockResolvedValue(new Response(null, { status: 204 })))
    await expect(api('/api/v1/worker/jobs/claim')).resolves.toBeUndefined()
  })
})
