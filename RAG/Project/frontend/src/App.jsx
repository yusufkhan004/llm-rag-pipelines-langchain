import React, { useState } from 'react';
import { Send, Loader2, Youtube } from 'lucide-react';

export default function YouTubeRAGApp() {
  const [videoId, setVideoId] = useState('');
  const [isIndexed, setIsIndexed] = useState(false);
  const [loading, setLoading] = useState(false);
  const [query, setQuery] = useState('');
  const [chatHistory, setChatHistory] = useState([]);

  const handleIndex = async () => {
    setLoading(true);
    try {
      // Calls the FastAPI /api/index endpoint
      const res = await fetch('http://localhost:8000/api/index', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ video_id: videoId })
      });
      if (res.ok) setIsIndexed(true);
    } catch (error) {
      console.error("Indexing failed", error);
    }
    setLoading(false);
  };

  const handleQuery = async (e) => {
    e.preventDefault();
    if (!query) return;

    const userMessage = { role: 'user', content: query };
    setChatHistory([...chatHistory, userMessage]);
    setQuery('');
    setLoading(true);

    try {
      // Calls the FastAPI /api/query endpoint
      const res = await fetch('http://localhost:8000/api/query', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ question: userMessage.content })
      });
      const data = await res.json();
      
      setChatHistory(prev => [...prev, { role: 'assistant', content: data.answer }]);
    } catch (error) {
      console.error("Query failed", error);
    }
    setLoading(false);
  };

  return (
    <div className="min-h-screen bg-slate-50 flex flex-col items-center py-10 font-sans">
      <div className="w-full max-w-3xl bg-white shadow-xl rounded-2xl overflow-hidden flex flex-col h-[85vh]">
        
        {/* Header */}
        <div className="bg-slate-900 text-white p-6 flex items-center space-x-3">
          <Youtube size={28} className="text-red-500" />
          <h1 className="text-xl font-bold tracking-wide">Video Intelligence AI</h1>
        </div>

        {/* Indexing Section */}
        <div className="p-6 border-b border-slate-100 bg-slate-50 flex space-x-4">
          <input 
            type="text" 
            placeholder="Enter YouTube Video ID (e.g., Gfr50f6ZBvo)" 
            value={videoId}
            onChange={(e) => setVideoId(e.target.value)}
            className="flex-1 px-4 py-2 border border-slate-300 rounded-lg focus:ring-2 focus:ring-blue-500 outline-none transition"
          />
          <button 
            onClick={handleIndex}
            disabled={loading || !videoId}
            className="bg-blue-600 hover:bg-blue-700 text-white px-6 py-2 rounded-lg font-medium transition disabled:opacity-50 flex items-center"
          >
            {loading && !isIndexed ? <Loader2 className="animate-spin mr-2" size={18} /> : null}
            {isIndexed ? 'Re-Index' : 'Index Video'}
          </button>
        </div>

        {/* Chat Interface */}
        <div className="flex-1 overflow-y-auto p-6 space-y-6 bg-white">
          {chatHistory.length === 0 ? (
            <div className="h-full flex flex-col items-center justify-center text-slate-400">
              <p>Index a video to start asking questions.</p>
            </div>
          ) : (
            chatHistory.map((msg, idx) => (
              <div key={idx} className={`flex ${msg.role === 'user' ? 'justify-end' : 'justify-start'}`}>
                <div className={`max-w-[80%] rounded-2xl p-4 ${msg.role === 'user' ? 'bg-blue-600 text-white rounded-br-none' : 'bg-slate-100 text-slate-800 rounded-bl-none'}`}>
                  {msg.content}
                </div>
              </div>
            ))
          )}
          {loading && isIndexed && (
            <div className="flex justify-start">
              <div className="bg-slate-100 text-slate-800 rounded-2xl rounded-bl-none p-4 flex items-center space-x-2">
                <div className="w-2 h-2 bg-slate-400 rounded-full animate-bounce" />
                <div className="w-2 h-2 bg-slate-400 rounded-full animate-bounce" style={{ animationDelay: '0.2s' }} />
                <div className="w-2 h-2 bg-slate-400 rounded-full animate-bounce" style={{ animationDelay: '0.4s' }} />
              </div>
            </div>
          )}
        </div>

        {/* Input Form */}
        <form onSubmit={handleQuery} className="p-4 border-t border-slate-100 bg-white">
          <div className="flex items-center space-x-2 bg-slate-50 border border-slate-200 rounded-xl p-2 focus-within:ring-2 focus-within:ring-blue-500 transition">
            <input 
              type="text" 
              placeholder="Ask anything about the video..." 
              value={query}
              onChange={(e) => setQuery(e.target.value)}
              disabled={!isIndexed}
              className="flex-1 bg-transparent px-2 py-2 outline-none disabled:opacity-50 text-slate-700"
            />
            <button 
              type="submit" 
              disabled={!isIndexed || !query}
              className="bg-blue-600 hover:bg-blue-700 text-white p-3 rounded-lg transition disabled:opacity-50"
            >
              <Send size={18} />
            </button>
          </div>
        </form>

      </div>
    </div>
  );
}