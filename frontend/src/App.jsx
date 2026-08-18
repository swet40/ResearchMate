import React, { useState, useRef } from 'react'
import axios from 'axios'
import './styles.css'

const API = import.meta.env.VITE_API_URL || 'http://localhost:8000'

export default function App(){
  const [selectedFiles, setSelectedFiles] = useState(null)
  const [uploadedDocs, setUploadedDocs] = useState([]) // {file, chunks}
  const [messages, setMessages] = useState([]) // {role: 'user'|'assistant', text, sources}
  const [input, setInput] = useState('')
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState(null)
  const fileInputRef = useRef()

  const upload = async () => {
    setError(null)
    if(!selectedFiles || selectedFiles.length === 0) {
      setError('No files selected')
      return
    }
    const fd = new FormData()
    for(const f of selectedFiles) fd.append('files', f)
    setLoading(true)
    try{
      const res = await axios.post(`${API}/files/upload`, fd)
      const idx = res.data.index_result || {}
      const files = idx.files || []
      // merge into uploadedDocs
      setUploadedDocs(prev => [...prev, ...files])
    }catch(e){
      setError(e?.response?.data || e.message)
    }finally{
      setLoading(false)
      setSelectedFiles(null)
      if(fileInputRef.current) fileInputRef.current.value = null
    }
  }

  const sendQuestion = async () =>{
    setError(null)
    const q = (input || '').trim()
    if(!q) return
    // add user message
    setMessages(m => [...m, {role:'user', text: q}])
    setInput('')
    setLoading(true)
    try{
      const res = await axios.post(`${API}/qa/ask`, {question: q})
      const gen = res.data.generation || {}
      const retrieval = res.data.retrieval || {}
      const assistantText = gen.answer || 'No answer returned.'
      const sources = gen.sources || []
      setMessages(m => [...m, {role:'assistant', text: assistantText, sources, retrieval, agent_log: res.data.agent_log || []}])
    }catch(e){
      setError(e?.response?.data || e.message)
    }finally{
      setLoading(false)
    }
  }

  return (
    <div className="container">
      <header className="header">
        <h1>ResearchMate</h1>
      </header>

      <main className="main">
        <aside className="sidebar">
          <section className="upload">
            <h3>Upload PDFs</h3>
            <input ref={fileInputRef} type="file" multiple accept="application/pdf" onChange={e=>setSelectedFiles(e.target.files)} />
            <button onClick={upload} disabled={loading}>Upload</button>
            {loading && <div className="muted">Processing...</div>}
            {error && <div className="error">{JSON.stringify(error)}</div>}
          </section>

          <section className="docs">
            <h3>Indexed Documents</h3>
            {uploadedDocs.length === 0 ? (
              <div className="muted">No documents indexed yet.</div>
            ) : (
              <ul>
                {uploadedDocs.map((d, i) => (
                  <li key={`${d.file}-${i}`}>{d.file} ({d.chunks} chunks)</li>
                ))}
              </ul>
            )}
          </section>
        </aside>

        <section className="chat">
          <div className="messages">
            {messages.length === 0 && <div className="muted">Ask a question to get started.</div>}
            {messages.map((m, idx) => (
              <div key={idx} className={`message ${m.role}`}>
                <div className="message-text">{m.text}</div>
                {m.role === 'assistant' && m.sources && m.sources.length > 0 && (
                  <div className="sources">
                    <strong>Sources:</strong>
                    <ul>
                      {m.sources.map((s, i) => (
                        <li key={i}>{s.file} — pages: {Array.isArray(s.pages) ? s.pages.join(', ') : s.pages}</li>
                      ))}
                    </ul>
                  </div>
                )}
                {m.role === 'assistant' && m.agent_log && m.agent_log.length > 0 && (
                  <details className="agent-log">
                    <summary>Agent log</summary>
                    <pre>{m.agent_log.join('\n')}</pre>
                  </details>
                )}
              </div>
            ))}
          </div>

          <div className="composer">
            <input value={input} onChange={e=>setInput(e.target.value)} placeholder="Enter your question..." onKeyDown={e=>{ if(e.key==='Enter') sendQuestion()}} />
            <button onClick={sendQuestion} disabled={loading || !input}>Send</button>
          </div>
          {loading && <div className="loading">Loading...</div>}
        </section>
      </main>

      <footer className="footer">
        <div className="muted">ResearchMate — upload PDFs and ask grounded questions.</div>
      </footer>
    </div>
  )
}
