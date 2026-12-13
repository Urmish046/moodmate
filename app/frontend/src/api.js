export async function getModels() { return request('/api/models') }
export async function getBenchmarks() { return request('/api/benchmarks') }
export async function analyze({ modality, text, image, models }) {
  const form = new FormData()
  form.set('modality', modality); form.set('text', text || ''); form.set('models', models.join(','))
  if (image) form.set('image', image)
  return request('/api/predict', { method: 'POST', body: form })
}
async function request(url, options) {
  const response = await fetch(url, options)
  const body = await response.json().catch(() => ({}))
  if (!response.ok) throw new Error(body.detail || body.message || 'Something went wrong. Please try again.')
  return body
}
