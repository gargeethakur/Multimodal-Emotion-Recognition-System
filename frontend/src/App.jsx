import { useState } from 'react'
import FaceAnalysis from './components/FaceAnalysis'
import TextAnalysis from './components/TextAnalysis'
import './styles/globals.css'

export default function App() {
  const [activeTab, setActiveTab] = useState('face')

  return (
    <div className="app">
      <header className="header">
        <div className="logo">
          <span className="logo-icon">🧠</span>
          <div>
            <h1>EmotionAI</h1>
            <p>Multimodal Emotion Detection</p>
          </div>
        </div>
        <div className="status-badge">
          <span className="dot"></span>
          Live
        </div>
      </header>

      <div className="tabs">
        <button
          className={`tab ${activeTab === 'face' ? 'active' : ''}`}
          onClick={() => setActiveTab('face')}
        >
          Face Analysis
        </button>
        <button
          className={`tab ${activeTab === 'text' ? 'active' : ''}`}
          onClick={() => setActiveTab('text')}
        >
          Text Sentiment
        </button>
      </div>

      <main className="main">
        {activeTab === 'face' ? <FaceAnalysis /> : <TextAnalysis />}
      </main>
    </div>
  )
}