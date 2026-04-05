import { useRef, useState, useCallback } from 'react'
import Webcam from 'react-webcam'
import EmotionResult from './EmotionResult'
import { analyzeFace } from '../api/emotionApi'

export default function FaceAnalysis() {
  const webcamRef = useRef(null)
  const [camOn, setCamOn] = useState(false)
  const [result, setResult] = useState(null)
  const [loading, setLoading] = useState(false)
  const [snapshot, setSnapshot] = useState(null)
  const [error, setError] = useState(null)

  const capture = useCallback(async () => {
    if (!webcamRef.current) return
    const imageSrc = webcamRef.current.getScreenshot()
    if (!imageSrc) return

    setSnapshot(imageSrc)
    setLoading(true)
    setError(null)

    try {
      const data = await analyzeFace(imageSrc)
      setResult(data)
    } catch (e) {
      setError('Failed to analyze. Make sure the backend is running.')
    } finally {
      setLoading(false)
    }
  }, [webcamRef])

  return (
    <div className="two-col">
      <div className="card">
        <div style={{ fontSize: '11px', color: 'rgba(255,255,255,0.25)', letterSpacing: '1px', marginBottom: '1rem' }}>
          LIVE CAMERA
        </div>

        <div style={{
          background: '#05050a', borderRadius: '12px',
          overflow: 'hidden', aspectRatio: '4/3',
          display: 'flex', alignItems: 'center', justifyContent: 'center'
        }}>
          {camOn ? (
            <Webcam
              ref={webcamRef}
              screenshotFormat="image/jpeg"
              style={{ width: '100%', height: '100%', objectFit: 'cover', transform: 'scaleX(-1)' }}
              mirrored={true}
            />
          ) : (
            <div style={{ textAlign: 'center', color: 'rgba(255,255,255,0.2)' }}>
              <div style={{ fontSize: '40px', marginBottom: '8px' }}>📷</div>
              <p style={{ fontSize: '13px' }}>Camera not started</p>
            </div>
          )}
        </div>

        {snapshot && (
          <img
            src={snapshot}
            alt="snapshot"
            style={{ width: '100%', borderRadius: '10px', marginTop: '10px', border: '1px solid rgba(255,255,255,0.07)' }}
          />
        )}

        <div style={{ display: 'flex', gap: '10px', marginTop: '1rem', flexWrap: 'wrap' }}>
          {!camOn ? (
            <button className="btn btn-primary" onClick={() => setCamOn(true)}>
              ▶ Start Camera
            </button>
          ) : (
            <>
              <button className="btn btn-danger" onClick={() => { setCamOn(false); setSnapshot(null) }}>
                ■ Stop
              </button>
              <button
                className="btn btn-primary"
                onClick={capture}
                disabled={loading}
              >
                {loading ? 'Analyzing...' : '📸 Capture & Analyze'}
              </button>
            </>
          )}
        </div>

        {error && (
          <div style={{ marginTop: '10px', padding: '10px', background: 'rgba(239,68,68,0.1)', borderRadius: '8px', fontSize: '12px', color: '#f87171' }}>
            {error}
          </div>
        )}
      </div>

      <div className="card">
        <div style={{ fontSize: '11px', color: 'rgba(255,255,255,0.25)', letterSpacing: '1px', marginBottom: '1rem' }}>
          EMOTION RESULT
        </div>

        {loading && <div className="loading">Analyzing facial expression...</div>}
        {!loading && !result && (
          <div className="idle">
            <div style={{ fontSize: '40px', marginBottom: '8px' }}>🎭</div>
            <p>Start camera and capture<br />a frame to detect emotion</p>
          </div>
        )}
        {!loading && result && <EmotionResult result={result} type="face" />}
      </div>
    </div>
  )
}