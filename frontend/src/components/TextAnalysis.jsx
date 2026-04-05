import { useState } from 'react'
import EmotionResult from './EmotionResult'
import { analyzeText } from '../api/emotionApi'

const EXAMPLES = [
  "I just got promoted! This is the best day of my life!",
  "I miss them so much. The house feels so empty without them.",
  "This is absolutely unacceptable! I've been waiting for hours!",
  "I have a big presentation tomorrow and I'm terrified.",
  "I went to the store and bought some groceries. Ordinary day."
]

export default function TextAnalysis() {
  const [text, setText] = useState('')
  const [result, setResult] = useState(null)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState(null)

  const analyze = async () => {
    if (!text.trim() || loading) return
    setLoading(true)
    setError(null)
    try {
      const data = await analyzeText(text)
      setResult(data)
    } catch (e) {
      setError('Failed to analyze. Make sure the backend is running.')
    } finally {
      setLoading(false)
    }
  }

  return (
    <div className="two-col">
      <div className="card">
        <div style={{ fontSize: '11px', color: 'rgba(255,255,255,0.25)', letterSpacing: '1px', marginBottom: '1rem' }}>
          TEXT INPUT
        </div>

        <textarea
          value={text}
          onChange={e => setText(e.target.value)}
          placeholder="Type or paste any text — a tweet, review, message..."
          maxLength={2000}
        />

        <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginTop: '8px' }}>
          <span style={{ fontSize: '11px', color: 'rgba(255,255,255,0.2)' }}>{text.length} / 2000</span>
          <button className="btn" style={{ background: 'rgba(255,255,255,0.05)', color: 'rgba(255,255,255,0.5)', border: '1px solid rgba(255,255,255,0.1)' }} onClick={() => { setText(''); setResult(null) }}>
            Clear
          </button>
        </div>

        <button
          className="btn btn-primary"
          style={{ width: '100%', justifyContent: 'center', marginTop: '1rem', padding: '13px' }}
          onClick={analyze}
          disabled={loading || !text.trim()}
        >
          {loading ? 'Analyzing...' : '🔍 Analyze Sentiment & Emotion'}
        </button>

        <div style={{ marginTop: '1rem' }}>
          <div style={{ fontSize: '11px', color: 'rgba(255,255,255,0.2)', marginBottom: '8px' }}>QUICK EXAMPLES</div>
          <div style={{ display: 'flex', flexWrap: 'wrap', gap: '6px' }}>
            {['😄 Happy', '😢 Sad', '😤 Angry', '😨 Fearful', '😐 Neutral'].map((label, i) => (
              <button
                key={i}
                className="btn"
                style={{ fontSize: '11px', padding: '5px 12px', background: 'rgba(255,255,255,0.05)', color: 'rgba(255,255,255,0.5)', border: '1px solid rgba(255,255,255,0.1)' }}
                onClick={() => setText(EXAMPLES[i])}
              >
                {label}
              </button>
            ))}
          </div>
        </div>

        {error && (
          <div style={{ marginTop: '10px', padding: '10px', background: 'rgba(239,68,68,0.1)', borderRadius: '8px', fontSize: '12px', color: '#f87171' }}>
            {error}
          </div>
        )}
      </div>

      <div className="card">
        <div style={{ fontSize: '11px', color: 'rgba(255,255,255,0.25)', letterSpacing: '1px', marginBottom: '1rem' }}>
          SENTIMENT RESULT
        </div>

        {loading && <div className="loading">Analyzing sentiment...</div>}
        {!loading && !result && (
          <div className="idle">
            <div style={{ fontSize: '40px', marginBottom: '8px' }}>📝</div>
            <p>Enter some text and click<br />"Analyze" to get started</p>
          </div>
        )}
        {!loading && result && <EmotionResult result={result} type="text" />}
      </div>
    </div>
  )
}