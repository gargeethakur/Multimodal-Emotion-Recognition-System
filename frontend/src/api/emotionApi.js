import axios from 'axios'

const API_BASE = 'http://127.0.0.1:5000/api'

export const analyzeFace = async (base64Image) => {
  const response = await axios.post(`${API_BASE}/face/predict`, {
    image: base64Image
  })
  return response.data
}

export const analyzeText = async (text) => {
  const response = await axios.post(`${API_BASE}/text/predict`, {
    text: text
  })
  return response.data
}

export const checkHealth = async () => {
  const response = await axios.get(`${API_BASE}/health`)
  return response.data
}