const MOOD_BY_LABEL = {
  sadness: 'sad',
  sad: 'sad',
  joy: 'happy',
  happy: 'happy',
  love: 'love',
  anger: 'angry',
  angry: 'angry',
  fear: 'fear',
  surprise: 'surprise',
  disgust: 'disgust',
  neutral: 'neutral',
}

export function normalizeBunnyMood(label, mode = 'text') {
  const normalized = String(label || '').trim().toLowerCase()
  if (mode === 'face' && ['happy', 'sad', 'angry', 'fear', 'surprise', 'disgust', 'neutral'].includes(normalized)) {
    return MOOD_BY_LABEL[normalized]
  }
  return MOOD_BY_LABEL[normalized] || 'neutral'
}
