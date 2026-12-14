const tips = {
  angry: ["Sounds like you're angry. Take five slow breaths before you reply.", 'Step away for a few minutes or take a short walk.', 'Write down what upset you, then decide what to say.'],
  sad: ["It sounds like you're feeling sad. I'm here with you. 💜", 'Be gentle with yourself today. Rest if you need to.', 'Talking to someone you trust can really help.'],
  fear: ["It sounds like you're feeling scared. You're safe here.", 'Try breathing in for four, out for six.', 'Pick one small thing you can do next. Just one.'],
  happy: ["It sounds like you're happy! That's lovely. ✨", 'Hold on to this moment. Maybe note what made it good.', 'Share your good news with someone you like!'],
  love: ["It sounds like you're feeling love and warmth. 💗", 'Tell that person how much they mean to you.', "Kind words can make someone's whole day."],
  surprise: ["It sounds like something surprised you!", 'Take a breath and let it sink in.', 'Then decide how you feel about it.'],
  disgust: ['It looks like something felt unpleasant.', 'Step back from it if you can.', 'A sip of water and fresh air can help.'],
  neutral: ["I'm not sure how you're feeling. Want to tell me more?"],
  confused: ["I'm not sure how you're feeling. Want to tell me more?"],
  welcome: ["Hi, I'm Mochi! Pick Text or Face.", 'Type how you feel, or upload a face photo.', 'Choose a model, then press Analyze!'],
  oops: ["Let's adjust the input and try again."]
}

export function getGuideTips({ stage, mood = 'neutral', lowConfidence = false, mode = 'text', errorMessage = '' } = {}) {
  let key = mood
  let pointAt = mode === 'face' ? 'face-input' : 'text-input'
  if (stage === 'loading') return { tips: [], pointAt: 'analyze-button' }
  if (stage === 'error') {
    const message = String(errorMessage).toLowerCase()
    const tip = message.includes('image') || message.includes('file') || message.includes('png')
      ? "That file isn't an image. Please upload a JPG or PNG."
      : tips.oops[0]
    return { tips: [tip], pointAt }
  }
  if (lowConfidence || stage === 'lowConfidence') key = 'confused'
  if (['welcome', 'chooseInput', 'chooseModel', 'ready'].includes(stage)) {
    key = 'welcome'
    pointAt = stage === 'chooseModel' ? 'model-selector' : stage === 'ready' ? 'analyze-button' : pointAt
  }
  return { tips: tips[key] || tips.neutral, pointAt: stage === 'result' ? 'xai-view' : pointAt }
}
