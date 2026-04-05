const EMOTION_COLORS = {
  happy: '#4ade80', sad: '#60a5fa', angry: '#f87171',
  fearful: '#c084fc', surprised: '#fbbf24', disgusted: '#a3e635',
  neutral: '#94a3b8', fear: '#c084fc', disgust: '#a3e635',
  surprise: '#fbbf24', joy: '#4ade80', love: '#f472b6',
  anger: '#f87171', sadness: '#60a5fa'
}

const EMOTION_EMOJIS = {
  happy: '😊', sad: '😢', angry: '😤', fear: '😨', fearful: '😨',
  surprised: '😲', surprise: '😲', disgusted: '🤢', disgust: '🤢',
  neutral: '😐', joy: '😄', love: '❤️', anger: '😠',
  sadness: '😭', calm: '😌'
}

export default function EmotionResult({ result, type }) {
  if (!result) return null

  const emotion = result.emotion
  const scores = result.scores || {}
  const emoji = EMOTION_EMOJIS[emotion] || '🎭'
  const confidence = result.confidence || 0

  const sortedScores = Object.entries(scores)
    .sort((a, b) => b[1] - a[1])
    .slice(0, 7)

  return (
    <div>
      <div style={{ textAlign: 'center', padding: '1rem 0' }}>
        <span style={{ fontSize: '56px', display: 'block', marginBottom: '8px' }}>
          {emoji}
        </span>
        <div className="emotion-label">
          {emotion.charAt(0).toUpperCase() + emotion.slice(1)}
        </div>
        <div className="emotion-conf">
          Confidence: {confidence.toFixed(1)}%
          {type === 'text' && result.sentiment && (
            <span style={{
              marginLeft: '10px',
              padding: '2px 10px',
              borderRadius: '100px',
              fontSize: '11px',
              background: result.sentiment === 'positive'
                ? 'rgba(74,222,128,0.15)'
                : result.sentiment === 'negative'
                ? 'rgba(248,113,113,0.15)'
                : 'rgba(255,255,255,0.08)',
              color: result.sentiment === 'positive'
                ? '#4ade80'
                : result.sentiment === 'negative'
                ? '#f87171'
                : '#94a3b8'
            }}>
              {result.sentiment}
            </span>
          )}
        </div>
      </div>

      <div style={{ marginTop: '1.5rem' }}>
        {sortedScores.map(([name, value]) => (
          <div key={name} className="bar-row">
            <span className="bar-name">{name}</span>
            <div className="bar-track">
              <div
                className="bar-fill"
                style={{
                  width: `${value}%`,
                  background: EMOTION_COLORS[name] || '#7c5cbf'
                }}
              />
            </div>
            <span className="bar-pct">{value.toFixed(0)}%</span>
          </div>
        ))}
      </div>
    </div>
  )
}